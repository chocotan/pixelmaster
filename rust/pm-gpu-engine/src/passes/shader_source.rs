//! Small, explicit WGSL specializations. Each slot contains the implementation
//! for a standalone pass. Variants select a different I/O boundary only.
use anyhow::{ensure, Context, Result};
use std::fmt::Write;

const TILE_DOMAIN: &str = include_str!("../shaders/tile_domain.wgsl");

pub(crate) struct Slot<'a> {
    prefix: &'a str,
    pub body: &'a str,
    suffix: &'a str,
}

impl Slot<'_> {
    pub fn bind(&self, value: &str) -> String {
        [self.prefix, value, self.suffix].concat()
    }
}

/// Named slots must be unique and non-nested. Use WGSL comments so a raw
/// module and the disk-loaded production variant are both parseable.
pub(crate) fn slot<'a>(source: &'a str, name: &str) -> Result<Slot<'a>> {
    let marker = format!("/*@{name}*/");
    let (prefix, rest) = source
        .split_once(&marker)
        .with_context(|| format!("missing WGSL slot {name}"))?;
    let (body, suffix) = rest
        .split_once("/*@end*/")
        .with_context(|| format!("unterminated WGSL slot {name}"))?;
    ensure!(
        !body.contains("/*@") && !suffix.contains(&marker),
        "ambiguous WGSL slot {name}"
    );
    Ok(Slot {
        prefix,
        body,
        suffix,
    })
}

/// The two-dimensional lanes run in global pixels and write to a local tile.
/// A row-segment invocation has its own indexing and range check.
pub(crate) fn tile_entries(source: &str, tile: &str) -> Result<String> {
    const BUILTIN: &str = "@builtin(global_invocation_id)";
    let mut out = String::with_capacity(TILE_DOMAIN.len() + source.len());
    out.push_str(TILE_DOMAIN);
    let mut rest = source;
    let mut entries = 0;
    while let Some((before, after)) = rest.split_once(BUILTIN) {
        let (declaration, body) = after.split_once('{').context("missing WGSL entry body")?;
        out.push_str(before);
        out.push_str(BUILTIN);
        let argument: String = declaration.split_whitespace().collect();
        match argument.as_str() {
            "segment_id:vec3u)" => {
                out.push_str(declaration);
                out.push('{');
            }
            "id:vec3u)" => {
                writeln!(
                    out,
                    " tile_id:vec3u) {{
    if any(tile_id.xy>={tile}.zw) {{return;}}
    let id=tile_global(tile_id,{tile});"
                )?;
                entries += 1;
            }
            _ => anyhow::bail!("unsupported WGSL tile entry: {declaration}"),
        }
        rest = body;
    }
    ensure!(entries > 0, "no WGSL tile entries");
    out.push_str(rest);
    Ok(out)
}

/// Balanced calls rather than regex: sample coordinate expressions contain nested calls/commas.
pub(crate) fn calls(
    source: &str,
    function: &str,
    mut transform: impl FnMut(&[&str]) -> Result<String>,
) -> Result<String> {
    let needle = format!("{function}(");
    let mut out = String::new();
    let mut cursor = 0;
    while let Some(relative) = source[cursor..].find(&needle) {
        let start = cursor + relative;
        out.push_str(&source[cursor..start]);
        let body = start + needle.len();
        let mut depth = 0i32;
        let mut split = body;
        let mut args = Vec::new();
        let mut end = None;
        for (i, ch) in source[body..].char_indices() {
            match ch {
                '(' | '[' => depth += 1,
                ')' if depth == 0 => {
                    args.push(source[split..body + i].trim());
                    end = Some(body + i + 1);
                    break;
                }
                ')' | ']' => depth -= 1,
                ',' if depth == 0 => {
                    args.push(source[split..body + i].trim());
                    split = body + i + 1;
                }
                _ => (),
            }
        }
        cursor = end.context("unbalanced production WGSL call")?;
        out.push_str(&transform(&args)?);
    }
    out.push_str(&source[cursor..]);
    Ok(out)
}

pub(crate) fn function_range(source: &str, name: &str) -> Result<std::ops::Range<usize>> {
    let start = source
        .find(&format!("fn {name}("))
        .context("production sample function missing")?;
    let brace = start
        + source[start..]
            .find('{')
            .context("WGSL function body missing")?;
    let mut depth = 0;
    for (i, c) in source[brace..].char_indices() {
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Ok(start..brace + i + 1);
            }
        }
    }
    anyhow::bail!("unclosed production sample function")
}
