//! Audit literal arguments at the desktop's translation boundaries. The Rust
//! parser handles whitespace, escapes, raw strings, comments and nested calls.
use super::syntax::{parse, test_item, test_only};
use anyhow::{bail, Context, Result};
use proc_macro2::{TokenStream, TokenTree};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use syn::visit::{self, Visit};
use syn::{Expr, ExprCall, ExprMethodCall, Item, Lit, LitStr, Stmt};

fn literal(expr: &Expr) -> Option<&LitStr> {
    match expr {
        Expr::Lit(value) => match &value.lit {
            Lit::Str(text) => Some(text),
            _ => None,
        },
        Expr::Paren(value) => literal(&value.expr),
        Expr::Reference(value) => literal(&value.expr),
        _ => None,
    }
}

fn dictionary(file: &syn::File) -> Result<HashSet<String>> {
    for item in &file.items {
        let Item::Const(entries) = item else { continue };
        if entries.ident != "ENTRIES" {
            continue;
        }
        let Expr::Reference(reference) = entries.expr.as_ref() else {
            break;
        };
        let Expr::Array(array) = reference.expr.as_ref() else {
            break;
        };
        let mut keys = HashSet::new();
        for row in &array.elems {
            let Expr::Tuple(pair) = row else {
                bail!("expected a bilingual ENTRIES tuple")
            };
            let zh = pair
                .elems
                .first()
                .and_then(literal)
                .context("missing ENTRIES key")?;
            let en = pair
                .elems
                .get(1)
                .and_then(literal)
                .context("missing ENTRIES translation")?;
            anyhow::ensure!(
                !en.value().trim().is_empty(),
                "empty translation for {:?}",
                zh.value()
            );
            keys.insert(zh.value());
        }
        return Ok(keys);
    }
    bail!("cannot find the i18n/en.rs ENTRIES dictionary");
}

fn is_language_switch(expr: &Expr) -> bool {
    match expr {
        Expr::Unary(op) => is_language_switch(&op.expr),
        Expr::Paren(group) => is_language_switch(&group.expr),
        Expr::Call(call) => matches!(call.func.as_ref(), Expr::Path(path)
            if path.path.segments.last().is_some_and(|s| s.ident == "is_en")),
        _ => false,
    }
}

#[derive(Default)]
struct Usage {
    keys: BTreeMap<String, String>,
    untranslated: Vec<String>,
}

struct Scan<'a> {
    file: &'a Path,
    usage: &'a mut Usage,
}

impl Scan<'_> {
    // Collect only text returned by the expression. Arguments passed to
    // pick(zh, en), format!, or another dynamic helper are not dictionary keys.
    fn text(&mut self, expr: &Expr) {
        if let Some(value) = literal(expr) {
            if has_han(&value.value()) {
                self.usage.keys.entry(value.value()).or_insert_with(|| {
                    format!("{}:{}", self.file.display(), value.span().start().line)
                });
            }
            return;
        }
        match expr {
            Expr::Paren(e) => self.text(&e.expr),
            Expr::Reference(e) => self.text(&e.expr),
            Expr::Array(e) => {
                for item in &e.elems {
                    self.text(item);
                }
            }
            Expr::Block(e) => self.tail(&e.block),
            Expr::If(e) if !is_language_switch(&e.cond) => {
                self.tail(&e.then_branch);
                if let Some((_, other)) = &e.else_branch {
                    self.text(other);
                }
            }
            Expr::Match(e) if !is_language_switch(&e.expr) => {
                for arm in &e.arms {
                    self.text(&arm.body);
                }
            }
            Expr::Call(e) if matches!(e.func.as_ref(), Expr::Path(path) if path.path.is_ident("Some")) => {
                if let Some(text) = e.args.first() {
                    self.text(text);
                }
            }
            _ => {}
        }
    }

    fn tail(&mut self, block: &syn::Block) {
        if let Some(Stmt::Expr(expr, None)) = block.stmts.last() {
            self.text(expr);
        }
    }

    // Macro inputs are token trees, not ordinary expressions in syn's visitor.
    // Parse comma-separated expressions, including control!(..., hint: Some(...)).
    fn macro_inputs(&mut self, tokens: TokenStream, labels: &[usize]) {
        let parts: Vec<_> = tokens.into_iter().collect();
        for (index, part) in parts
            .split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ','))
            .enumerate()
        {
            if part.is_empty() {
                continue;
            }
            let hint = matches!(part, [TokenTree::Ident(key), TokenTree::Punct(p), ..]
                if key == "hint" && p.as_char() == ':');
            let value = if hint { &part[2..] } else { part };
            if let Ok(expr) = syn::parse2::<Expr>(value.iter().cloned().collect()) {
                if hint || labels.contains(&index) {
                    self.text(&expr);
                }
                self.visit_expr(&expr);
            } else {
                for token in value {
                    if let TokenTree::Group(group) = token {
                        self.macro_inputs(group.stream(), &[]);
                    }
                }
            }
        }
    }
}

impl<'ast> Visit<'ast> for Scan<'_> {
    fn visit_item(&mut self, item: &'ast Item) {
        if !test_item(item) {
            visit::visit_item(self, item);
        }
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        let name = node
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        // The remaining arguments are field IDs, model names and other metadata.
        let labels: &[usize] = match name.as_str() {
            "control" | "face_slider" | "face_absolute" | "preset_grid" => &[1],
            "face_split" | "face_split_unipolar" => &[1, 3, 5],
            _ => &[],
        };
        self.macro_inputs(node.tokens.clone(), labels);
    }

    fn visit_impl_item_fn(&mut self, method: &'ast syn::ImplItemFn) {
        if !test_only(&method.attrs) {
            visit::visit_impl_item_fn(self, method);
        }
    }

    fn visit_expr_struct(&mut self, expr: &'ast syn::ExprStruct) {
        if expr
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "Control")
        {
            for field in &expr.fields {
                if matches!(&field.member, syn::Member::Named(name)
                    if name == "label" || name == "hint")
                {
                    self.text(&field.expr);
                }
            }
        }
        visit::visit_expr_struct(self, expr);
    }

    fn visit_expr_call(&mut self, call: &'ast ExprCall) {
        if let Expr::Path(path) = call.func.as_ref() {
            let mut segments = path.path.segments.iter().rev();
            let name = segments
                .next()
                .map(|s| s.ident.to_string())
                .unwrap_or_default();
            let button = segments.next().is_some_and(|s| s.ident == "Btn");
            let mask_widgets = self.file.starts_with("rust/pm-desktop/src/masks");
            let positions: &[usize] = match (name.as_str(), call.args.len()) {
                ("tr" | "tr_str", 1) | ("tr_fmt", 2) => &[0],
                ("new" | "custom", 1) if button => &[0],
                ("icon", 2) if button => &[1],
                ("button", 6) => &[3, 4],
                ("button_with_id", 7) => &[4, 5],
                ("button", 5) => &[3],
                ("button_with_id", 6) => &[4],
                ("hint" | "button_text", 2) => &[1],
                ("target" | "history_menu_row", 4) | ("zoom_menu_row" | "text", 5) => &[2],
                ("menu_row", 5) => &[3],
                ("chip_button", 4) => &[1],
                ("switch", 4) => &[1, 3],
                ("menu_item", 3) | ("menu_item_with_key", 4) if mask_widgets => &[1],
                ("link", 3) | ("label", 5) if mask_widgets => &[2],
                ("action", 4) if mask_widgets => &[3],
                ("action_with_id", 5) if mask_widgets => &[4],
                ("action", 5) if self.file.ends_with("adjust/dcp.rs") => &[2, 3],
                _ => &[],
            };
            for &index in positions {
                self.text(&call.args[index]);
            }
        }
        visit::visit_expr_call(self, call);
    }

    fn visit_expr_method_call(&mut self, method: &'ast ExprMethodCall) {
        match (method.method.to_string().as_str(), method.args.len()) {
            ("hint", 1) => self.text(&method.args[0]),
            ("button", 6) | ("option_pill", 5) => self.text(&method.args[2]),
            ("icon_button", 4) | ("segmented", 5) => self.text(&method.args[3]),
            ("checkbox" | "input", 6) => self.text(&method.args[4]),
            // Native egui methods do not consult the desktop dictionary.
            ("button" | "hint_text" | "on_hover_text" | "on_disabled_hover_text", 1) => {
                if let Some(value) = literal(&method.args[0]).filter(|v| has_han(&v.value())) {
                    self.usage.untranslated.push(format!(
                        "{}:{}: wrap the UI text in tr(): {:?}",
                        self.file.display(),
                        value.span().start().line,
                        value.value(),
                    ));
                }
            }
            _ => {}
        }
        visit::visit_expr_method_call(self, method);
    }
}

fn has_han(s: &str) -> bool {
    s.chars().any(|c| matches!(c, '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{323af}'))
}

pub(super) fn check(root: &Path) -> Result<()> {
    let src = root.join("rust/pm-desktop/src");
    let en = dictionary(&parse(&src.join("i18n/en.rs"))?)?;
    let mut files = Vec::new();
    super::collect_rs_files(&src, &mut files)?;
    files.sort();
    let mut usage = Usage::default();
    for path in &files {
        if path.ends_with("i18n/en.rs")
            || path.starts_with(src.join("tests"))
            || path
                .file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s == "tests" || s.ends_with("_tests"))
        {
            continue;
        }
        let file = parse(path)?;
        if !test_only(&file.attrs) {
            Scan {
                file: path.strip_prefix(root)?,
                usage: &mut usage,
            }
            .visit_file(&file);
        }
    }
    let mut missing = 0;
    for (key, site) in &usage.keys {
        if !en.contains(key) {
            eprintln!("[translations] MISSING {site}: {key:?}");
            missing += 1;
        }
    }
    for issue in &usage.untranslated {
        eprintln!("[translations] {issue}");
    }
    println!("[translations] checked {} en.rs keys, {} Chinese literals, {missing} missing, {} untranslated UI literals",
        en.len(), usage.keys.len(), usage.untranslated.len());
    anyhow::ensure!(
        missing == 0 && usage.untranslated.is_empty(),
        "translations check failed"
    );
    Ok(())
}
