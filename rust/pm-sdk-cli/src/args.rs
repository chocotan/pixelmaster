use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::PathBuf;

pub const HELP: &str = "PixelMaster standalone SDK client\n\
\n\
Usage:\n\
  pixelmaster defaults\n\
  pixelmaster probe [--config FILE]\n\
  pixelmaster analyze INPUT [--config FILE] [--force]\n\
  pixelmaster render INPUT --output FILE [--recipe FILE] [--config FILE]\n\
                     [--analyze] [--preview N]\n\
\n\
Commands:\n\
  defaults  Print the default versioned recipe as camelCase JSON.\n\
  probe     Print the SDK-selected backend identity as JSON.\n\
  analyze   Analyze a photo, reusing the SDK cache unless --force is set.\n\
  render    Export at full resolution, or render a preview with longest edge N.\n\
\n\
Options:\n\
  --config FILE  SDK configuration JSON; omitted means SdkConfig defaults.\n\
  --recipe FILE  Recipe JSON; omitted means neutral Recipe defaults.\n\
  --analyze      Ensure AI analysis exists before rendering.\n\
  --preview N    Positive integer preview size; omitted means full export.\n\
  --output FILE  Destination .jpg, .jpeg, .png, .tif, or .tiff file.\n\
  --force        Bypass analysis cache and regenerate model results.\n\
  -h, --help     Show this help.\n\
\n\
Input/output and config/recipe filenames are relative to the working directory.\n\
Paths inside config/recipe JSON are relative to their containing JSON file.\n\
Use -- before an INPUT filename beginning with a dash (put options first).\n\
Results are JSON on stdout; errors are on stderr with a nonzero exit status.\n";

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Help,
    Defaults,
    Probe {
        config: Option<PathBuf>,
    },
    Analyze {
        input: PathBuf,
        config: Option<PathBuf>,
        force: bool,
    },
    Render {
        input: PathBuf,
        config: Option<PathBuf>,
        recipe: Option<PathBuf>,
        output: PathBuf,
        analyze: bool,
        preview: Option<u32>,
    },
}

#[derive(Default)]
struct Options {
    positional: Vec<PathBuf>,
    values: HashMap<String, PathBuf>,
    switches: HashSet<String>,
}

impl Options {
    fn parse(
        args: impl IntoIterator<Item = OsString>,
        value_options: &[&str],
        switch_options: &[&str],
    ) -> Result<Self, String> {
        let mut parsed = Self::default();
        let mut args = args.into_iter();
        let mut positional_only = false;
        while let Some(arg) = args.next() {
            let arg_text = arg.to_str();
            if !positional_only && arg_text == Some("--") {
                positional_only = true;
                continue;
            }
            if !positional_only && arg_text.is_some_and(|arg| arg.starts_with('-')) {
                let option = arg_text.expect("checked UTF-8 above");
                if value_options.contains(&option) {
                    if parsed.values.contains_key(option) {
                        return Err(format!("duplicate option {option}"));
                    }
                    let value = args
                        .next()
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| format!("missing value for {option}"))?;
                    if value.to_str().is_some_and(|value| value.starts_with('-')) {
                        return Err(format!(
                            "missing value for {option}; found option {}",
                            value.to_string_lossy()
                        ));
                    }
                    parsed.values.insert(option.to_string(), value.into());
                } else if switch_options.contains(&option) {
                    if !parsed.switches.insert(option.to_string()) {
                        return Err(format!("duplicate option {option}"));
                    }
                } else {
                    return Err(format!("unknown option {option}"));
                }
            } else if arg.is_empty() {
                return Err("empty input path".into());
            } else {
                parsed.positional.push(arg.into());
            }
        }
        Ok(parsed)
    }

    fn no_input(&self, command: &str) -> Result<(), String> {
        if self.positional.is_empty() {
            Ok(())
        } else {
            Err(format!("{command} does not accept an input path"))
        }
    }

    fn input(&self, command: &str) -> Result<PathBuf, String> {
        match self.positional.as_slice() {
            [input] => Ok(input.clone()),
            [] => Err(format!("{command} requires an INPUT path")),
            _ => Err(format!("{command} accepts exactly one INPUT path")),
        }
    }

    fn value(&mut self, name: &str) -> Option<PathBuf> {
        self.values.remove(name)
    }
}

pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        return Err("missing command; run pixelmaster --help".into());
    };
    let command = command
        .to_str()
        .ok_or_else(|| "command must be valid UTF-8".to_string())?;
    let args: Vec<_> = args.collect();
    if matches!(command, "--help" | "-h" | "help") {
        if args.is_empty() {
            return Ok(Command::Help);
        }
        return Err("help does not accept arguments".into());
    }
    if !matches!(command, "defaults" | "probe" | "analyze" | "render") {
        return Err(format!("unknown command {command}; run pixelmaster --help"));
    }
    if args.len() == 1 && matches!(args[0].to_str(), Some("--help" | "-h")) {
        return Ok(Command::Help);
    }
    match command {
        "defaults" => {
            let options = Options::parse(args, &[], &[])?;
            options.no_input(command)?;
            Ok(Command::Defaults)
        }
        "probe" => {
            let mut options = Options::parse(args, &["--config"], &[])?;
            options.no_input(command)?;
            Ok(Command::Probe {
                config: options.value("--config"),
            })
        }
        "analyze" => {
            let mut options = Options::parse(args, &["--config"], &["--force"])?;
            Ok(Command::Analyze {
                input: options.input(command)?,
                config: options.value("--config"),
                force: options.switches.contains("--force"),
            })
        }
        "render" => {
            let mut options = Options::parse(
                args,
                &["--config", "--recipe", "--output", "--preview"],
                &["--analyze"],
            )?;
            let input = options.input(command)?;
            let output = options
                .value("--output")
                .ok_or_else(|| "render requires --output FILE".to_string())?;
            let preview = options
                .value("--preview")
                .map(|value| {
                    value
                        .to_str()
                        .and_then(|value| value.parse::<u32>().ok())
                        .filter(|value| *value > 0)
                        .ok_or_else(|| "--preview requires a positive 32-bit integer".to_string())
                })
                .transpose()?;
            Ok(Command::Render {
                input,
                config: options.value("--config"),
                recipe: options.value("--recipe"),
                output,
                analyze: options.switches.contains("--analyze"),
                preview,
            })
        }
        _ => unreachable!("commands validated above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(args: &[&str]) -> Result<Command, String> {
        parse(args.iter().map(OsString::from))
    }

    #[test]
    fn defaults_and_help_need_no_runtime() {
        assert_eq!(command(&["defaults"]).unwrap(), Command::Defaults);
        assert_eq!(command(&["--help"]).unwrap(), Command::Help);
        assert_eq!(command(&["render", "--help"]).unwrap(), Command::Help);
        assert!(command(&[]).is_err());
        assert!(command(&["missing"]).is_err());
    }

    #[test]
    fn render_defaults_to_full_export_and_preserves_paths() {
        assert_eq!(
            command(&["render", "photos/a b.ARW", "--output", "output/result.png"]).unwrap(),
            Command::Render {
                input: "photos/a b.ARW".into(),
                output: "output/result.png".into(),
                config: None,
                recipe: None,
                analyze: false,
                preview: None,
            }
        );
    }

    #[test]
    fn all_configured_render_options_are_forwarded() {
        assert_eq!(
            command(&[
                "render",
                "photo.ARW",
                "--output",
                "out.jpg",
                "--config",
                "sdk.json",
                "--recipe",
                "recipe.json",
                "--analyze",
                "--preview",
                "2048",
            ])
            .unwrap(),
            Command::Render {
                input: "photo.ARW".into(),
                output: "out.jpg".into(),
                config: Some("sdk.json".into()),
                recipe: Some("recipe.json".into()),
                analyze: true,
                preview: Some(2048),
            }
        );
        assert_eq!(
            command(&["analyze", "photo.ARW", "--force"]).unwrap(),
            Command::Analyze {
                input: "photo.ARW".into(),
                config: None,
                force: true,
            }
        );
    }

    #[test]
    fn rejects_unknown_duplicate_and_missing_options() {
        for args in [
            vec!["defaults", "--config", "sdk.json"],
            vec!["probe", "photo.ARW"],
            vec!["probe", "--config"],
            vec!["probe", "--config", "a", "--config", "b"],
            vec!["analyze"],
            vec!["analyze", "a", "b"],
            vec!["analyze", "a", "--force", "--force"],
            vec!["analyze", "a", "--analyze"],
            vec!["render", "a"],
            vec!["render", "a", "--output"],
            vec!["render", "a", "--output", "--analyze"],
            vec!["render", "a", "--output", "x.png", "--unknown"],
            vec!["render", "a", "--output", "x.png", "--preview", "0"],
            vec!["render", "a", "--output", "x.png", "--preview", "-1"],
            vec!["render", "a", "--output", "x.png", "--preview", "1.2"],
            vec![
                "render",
                "a",
                "--output",
                "x.png",
                "--preview",
                "4294967296",
            ],
        ] {
            assert!(
                command(&args).is_err(),
                "accepted invalid arguments: {args:?}"
            );
        }
    }

    #[test]
    fn accepts_dash_prefixed_input_after_separator() {
        assert_eq!(
            command(&["render", "--output", "out.png", "--", "-portrait.ARW"]).unwrap(),
            Command::Render {
                input: "-portrait.ARW".into(),
                output: "out.png".into(),
                config: None,
                recipe: None,
                analyze: false,
                preview: None,
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn paths_do_not_require_utf8() {
        use std::os::unix::ffi::OsStringExt;
        let input = OsString::from_vec(vec![b'p', 0xff, b'.', b'j', b'p', b'g']);
        let parsed = parse([OsString::from("analyze"), input.clone()]).unwrap();
        assert_eq!(
            parsed,
            Command::Analyze {
                input: input.into(),
                config: None,
                force: false
            }
        );
    }
}
