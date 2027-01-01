//! Lightweight ZH/EN internationalization with OS locale auto-detection and zero-allocation lookups.
//!
//! Startup resolution priority:
//! 1. `PM_LANG` environment override (`en` / `en_*` -> `En`, `zh` / `zh_*` -> `Zh`).
//! 2. Persisted user preference at `<config_dir>/lang`.
//! 3. OS system locale auto-detection (English locales -> `En`; everything else -> default `Zh`).

mod en;

use std::{
    borrow::Cow,
    env, fs,
    io::{self, Write},
    sync::atomic::{AtomicU8, Ordering},
};

/// Supported UI languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Lang {
    Zh = 0,
    En = 1,
}

impl Lang {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Zh => "zh",
            Self::En => "en",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Zh => Self::En,
            Self::En => Self::Zh,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::En,
            _ => Self::Zh,
        }
    }
}

static CURRENT_LANG: AtomicU8 = AtomicU8::new(Lang::Zh as u8);

/// Initialize active language at application startup.
pub fn init() -> Lang {
    let lang = resolve_startup_lang();
    CURRENT_LANG.store(lang as u8, Ordering::Relaxed);
    lang
}

/// Return the currently active UI language.
#[inline]
pub fn current_lang() -> Lang {
    Lang::from_u8(CURRENT_LANG.load(Ordering::Relaxed))
}

/// Fast check for English UI mode.
#[inline]
pub fn is_en() -> bool {
    current_lang() == Lang::En
}

/// Switch active UI language immediately and persist the preference to `<config_dir>/lang`.
pub fn set_lang(lang: Lang) {
    CURRENT_LANG.store(lang as u8, Ordering::Relaxed);
    if let Err(err) = save_lang(lang) {
        eprintln!("[i18n] failed to persist language preference: {err}");
    }
}

#[cfg(test)]
pub(crate) fn set_lang_transient(lang: Lang) {
    CURRENT_LANG.store(lang as u8, Ordering::Relaxed);
}

/// Toggle between Chinese and English, persisting the new selection.
pub fn toggle_lang() -> Lang {
    let next = current_lang().toggle();
    set_lang(next);
    next
}

/// Zero-allocation lookup for static Chinese UI strings.
///
/// In `Lang::Zh` mode this is an instant passthrough with zero hashing or allocation.
#[inline]
pub fn tr(zh: &'static str) -> &'static str {
    if !is_en() || zh.is_empty() {
        return zh;
    }
    en::lookup(zh).unwrap_or(zh)
}

/// Render named fields in translation order. Only scan the template, so paths
/// and errors containing literal braces are copied without interpretation.
pub(crate) fn tr_fmt(zh: &'static str, args: &[(&str, &dyn std::fmt::Display)]) -> String {
    use std::fmt::Write as _;

    let mut template = tr(zh);
    let mut out = String::with_capacity(template.len());
    while let Some((prefix, tail)) = template.split_once('{') {
        let Some((field, rest)) = tail.split_once('}') else {
            break;
        };
        out.push_str(prefix);
        if let Some((_, value)) = args.iter().find(|(name, _)| *name == field) {
            write!(out, "{value}").expect("write to String");
        } else {
            write!(out, "{{{field}}}").expect("write to String");
        }
        template = rest;
    }
    out.push_str(template);
    out
}

pub(crate) fn tr_photos(count: usize) -> String {
    if count == 1 {
        tr("1 张照片").to_owned()
    } else {
        tr_fmt("{count} 张照片", &[("count", &count)])
    }
}

/// Translate a dynamic string slice when in English mode.
///
/// Handles exact dictionary hits plus common structured runtime labels (such as
/// history steps, built-in preset groups, numbered persons/masks, and suffixes).
pub fn tr_str(s: &str) -> Cow<'_, str> {
    if !is_en() || s.is_empty() {
        return Cow::Borrowed(s);
    }
    if let Some(hit) = en::lookup(s) {
        return Cow::Borrowed(hit);
    }
    if let Some(translated) = translate_structured(s) {
        return Cow::Owned(translated);
    }
    Cow::Borrowed(s)
}

/// Convenience helper for selecting between Chinese and English slices.
#[inline]
pub fn pick<'a>(zh: &'a str, en: &'a str) -> &'a str {
    if is_en() { en } else { zh }
}

fn translate_structured(s: &str) -> Option<String> {
    if let Some(rest) = s.strip_prefix("内置 · ") {
        return Some(format!("Built-in · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("我的 · ") {
        return Some(format!("My Presets · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("预设：") {
        return Some(format!("Preset: {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("撤回预设：") {
        return Some(format!("Revert Preset: {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("批量预设：") {
        return Some(format!("Batch Preset: {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("人像美颜 · ") {
        return Some(format!("Portrait · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("面部重塑 · ") {
        return Some(format!("Face Reshape · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("批量同步 · ") {
        return Some(format!("Batch Sync · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("局部调节 · ") {
        return Some(format!("Local Adjustments · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("AI · ") {
        return Some(format!("AI · {}", tr_str(rest)));
    }
    if let Some(rest) = s.strip_prefix("所有人 · 部位 ") {
        return Some(format!("All People · Region {rest}"));
    }
    if let Some(rest) = s.strip_prefix("人物 ") {
        if let Some((num, tail)) = rest.split_once(" · ") {
            if num.chars().all(|c| c.is_ascii_digit()) {
                if let Some(sem) = tail.strip_prefix("部位 ") {
                    return Some(format!("Person {num} · Region {sem}"));
                }
                return Some(format!("Person {num} · {}", tr_str(tail)));
            }
        } else if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return Some(format!("Person {rest}"));
        }
    }
    if let Some(rest) = s.strip_prefix("蒙版 ") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return Some(format!("Mask {rest}"));
        }
    }
    if let Some(base) = s.strip_suffix(" (反相)") {
        return Some(format!("{} (Inverted)", tr_str(base)));
    }
    if let Some(base) = s.strip_suffix(" (副本)") {
        return Some(format!("{} (Copy)", tr_str(base)));
    }
    if let Some(base) = s.strip_suffix(" 副本") {
        return Some(format!("{} Copy", tr_str(base)));
    }
    if let Some(rest) = s.strip_prefix("重置") {
        if !rest.is_empty() {
            return Some(format!("Reset {}", tr_str(rest)));
        }
    }
    // Engine `PresetGroups::summary` pattern: "A · B 等 N 组" or "A · B"
    if let Some((head, tail)) = s.rsplit_once(" 等 ") {
        if let Some(n) = tail.strip_suffix(" 组") {
            let parts: Vec<String> = head.split(" · ").map(|p| tr_str(p).into_owned()).collect();
            return Some(format!("{} (+{} groups)", parts.join(" · "), n));
        }
    }
    if s.contains(" · ") {
        let parts: Vec<&str> = s.split(" · ").collect();
        if parts.len() >= 2 && parts.iter().any(|p| en::lookup(p).is_some()) {
            let translated: Vec<String> = parts.into_iter().map(|p| tr_str(p).into_owned()).collect();
            return Some(translated.join(" · "));
        }
    }
    None
}

fn resolve_startup_lang() -> Lang {
    // 1. Explicit environment override (`PM_LANG`).
    if let Ok(raw) = env::var("PM_LANG") {
        if let Some(lang) = parse_explicit_lang(&raw) {
            return lang;
        }
    }
    // 2. Persisted user preference (`<config_dir>/lang`).
    if let Some(lang) = load_saved_lang() {
        return lang;
    }
    // 3. OS system locale auto-detection (English -> En; everything else -> default Zh).
    detect_os_locale()
}

fn parse_explicit_lang(raw: &str) -> Option<Lang> {
    let norm = normalize_locale_token(raw)?;
    if is_english_locale(&norm) {
        Some(Lang::En)
    } else if is_chinese_locale(&norm) {
        Some(Lang::Zh)
    } else {
        None
    }
}

fn load_saved_lang() -> Option<Lang> {
    let dir = crate::style::config_dir()?;
    let raw = fs::read_to_string(dir.join("lang")).ok()?;
    parse_explicit_lang(&raw)
}

fn save_lang(lang: Lang) -> io::Result<()> {
    let dir = crate::style::config_dir()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing user config directory"))?;
    fs::create_dir_all(&dir)?;
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    file.write_all(lang.code().as_bytes())?;
    file.persist(dir.join("lang"))?;
    Ok(())
}

fn normalize_locale_token(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | ',' | ';'));
    if trimmed.is_empty() {
        return None;
    }
    // `LANGUAGE` / POSIX lists may separate fallbacks with `:`.
    let first = trimmed.split(':').next().unwrap_or(trimmed).trim();
    let base = first
        .split(['.', '@'])
        .next()
        .unwrap_or(first)
        .trim()
        .to_ascii_lowercase();
    let primary = base.split(['_', '-']).next().unwrap_or("");
    if !(2..=3).contains(&primary.len())
        || !primary.bytes().all(|b| b.is_ascii_alphabetic())
        || matches!(primary, "utf" | "iso" | "usc")
    {
        return None;
    }
    Some(base)
}

fn is_english_locale(norm: &str) -> bool {
    norm == "en" || norm.starts_with("en_") || norm.starts_with("en-")
}

fn is_chinese_locale(norm: &str) -> bool {
    norm == "zh" || norm.starts_with("zh_") || norm.starts_with("zh-")
}

fn map_os_locale(raw: &str) -> Option<Lang> {
    let norm = normalize_locale_token(raw)?;
    Some(if is_english_locale(&norm) {
        Lang::En
    } else {
        Lang::Zh
    })
}

fn env_posix_locale() -> Option<Lang> {
    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = env::var(key) {
            if let Some(lang) = map_os_locale(&val) {
                return Some(lang);
            }
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn macos_apple_languages() -> Option<Lang> {
    let output = std::process::Command::new("/usr/bin/defaults")
        .args(["read", "-g", "AppleLanguages"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let token = line
            .trim()
            .trim_matches(|c| matches!(c, '(' | ')' | ',' | '"' | '\''));
        if let Some(lang) = map_os_locale(token) {
            return Some(lang);
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn windows_user_locale() -> Option<Lang> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultLocaleName(lp_locale_name: *mut u16, cch_locale_name: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    // SAFETY: `buf` is a valid mutable UTF-16 buffer of length 85 (LOCALE_NAME_MAX_LENGTH).
    let len = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    if len > 1 {
        let count = (len as usize).min(buf.len()).saturating_sub(1);
        let locale = String::from_utf16_lossy(&buf[..count]);
        return map_os_locale(&locale);
    }
    None
}

fn detect_os_locale() -> Lang {
    #[cfg(target_os = "windows")]
    {
        if let Some(lang) = windows_user_locale() {
            return lang;
        }
        if let Some(lang) = env_posix_locale() {
            return lang;
        }
        Lang::Zh
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(lang) = env_posix_locale() {
            return lang;
        }
        if let Some(lang) = macos_apple_languages() {
            return lang;
        }
        Lang::Zh
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        env_posix_locale().unwrap_or(Lang::Zh)
    }
}
