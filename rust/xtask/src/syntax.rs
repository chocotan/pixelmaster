//! Source analysis shared by the architecture and translation checks.
use anyhow::{Context, Result};
use std::path::Path;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, Item, Member};

pub(super) fn parse(path: &Path) -> Result<syn::File> {
    let source =
        std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    syn::parse_file(&source).with_context(|| format!("parse {}", path.display()))
}

pub(super) fn test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("test")
            || (attr.path().is_ident("cfg")
                && attr
                    .parse_args::<syn::Path>()
                    .is_ok_and(|path| path.is_ident("test")))
    })
}

pub(super) fn test_item(item: &Item) -> bool {
    let attrs: &[Attribute] = match item {
        Item::Mod(m) => &m.attrs,
        Item::Fn(f) => &f.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Const(c) => &c.attrs,
        _ => &[],
    };
    test_only(attrs)
}

/// Inspect descriptors instead of assuming a fixed distance between creation
/// and the cache field. An earlier test module must not hide production code.
pub(super) struct PipelineCaches<'a> {
    pub file: &'a Path,
    pub violations: &'a mut Vec<String>,
}

impl<'ast> Visit<'ast> for PipelineCaches<'_> {
    fn visit_item(&mut self, item: &'ast Item) {
        if !test_item(item) {
            visit::visit_item(self, item);
        }
    }

    fn visit_impl_item_fn(&mut self, method: &'ast syn::ImplItemFn) {
        if !test_only(&method.attrs) {
            visit::visit_impl_item_fn(self, method);
        }
    }

    fn visit_expr_struct(&mut self, expr: &'ast syn::ExprStruct) {
        if expr.path.segments.last().is_some_and(|s| {
            s.ident == "ComputePipelineDescriptor" || s.ident == "RenderPipelineDescriptor"
        }) {
            for field in &expr.fields {
                if !matches!(&field.member, Member::Named(name) if name == "cache") {
                    continue;
                }
                if let Expr::Path(p) = &field.expr {
                    if let Some(none) = p.path.segments.last().filter(|s| s.ident == "None") {
                        self.violations.push(format!(
                            "{}:{}: pipeline descriptor passes None instead of a PipelineCache",
                            self.file.display(),
                            none.ident.span().start().line
                        ));
                    }
                }
            }
        }
        visit::visit_expr_struct(self, expr);
    }
}
