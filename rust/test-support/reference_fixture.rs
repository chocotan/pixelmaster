//! Explicit aliases for optional, local comparison fixtures. Never used by rendering.
use std::sync::OnceLock;

fn resolve(path: &str, aliases: &[(String, String)]) -> String {
    aliases
        .iter()
        .filter_map(|(logical, actual)| path.strip_suffix(logical).map(|prefix| (logical.len(), prefix, actual)))
        .max_by_key(|(length, _, _)| *length)
        .map_or_else(|| path.to_owned(), |(_, prefix, actual)| format!("{prefix}{actual}"))
}

pub fn name(path: &str) -> String {
    static ALIASES: OnceLock<Vec<(String, String)>> = OnceLock::new();
    let aliases = ALIASES.get_or_init(|| {
        let Some(file) = std::env::var_os("PM_REFERENCE_FIXTURE_MAP") else {
            return Vec::new();
        };
        std::fs::read_to_string(file)
            .expect("read PM_REFERENCE_FIXTURE_MAP")
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(|line| {
                let (logical, actual) = line.split_once('\t').expect("fixture alias requires two tab-separated paths");
                assert!(!logical.is_empty() && !actual.is_empty(), "fixture alias paths must not be empty");
                (logical.to_owned(), actual.to_owned())
            })
            .collect()
    });
    resolve(path, aliases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_aliases_preserve_unmapped_inputs_and_prefer_the_longest_suffix() {
        let aliases = vec![
            (".baseline.f32".into(), ".saved.f32".into()),
            ("part.baseline.f32".into(), "part.original.f32".into()),
            ("local-provider/check".into(), "/private/check.py".into()),
        ];
        assert_eq!(resolve("case.baseline.f32", &aliases), "case.saved.f32");
        assert_eq!(resolve("dir/part.baseline.f32", &aliases), "dir/part.original.f32");
        assert_eq!(resolve("local-provider/check", &aliases), "/private/check.py");
        assert_eq!(resolve("source.f32", &aliases), "source.f32");
        assert_eq!(resolve("source.f32", &[]), "source.f32");
    }
}
