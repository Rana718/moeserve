//! Splits the model's raw text into thinking, answer and tool calls while it streams.

use serde_json::{Map, Value as Json};

const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";

#[derive(Debug, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Thinking,
    Content,
    Tool,
}

pub struct Parser {
    mode: Mode,
    buffer: String,
    /// Whether the current section has produced text yet, to drop leading blank lines.
    started: bool,
    tools: Vec<Json>,
}

impl Parser {
    pub fn new(thinking: bool, tools: Vec<Json>) -> Self {
        Self {
            mode: if thinking {
                Mode::Thinking
            } else {
                Mode::Content
            },
            buffer: String::new(),
            started: false,
            tools,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buffer.push_str(text);
        let mut out = Vec::new();
        loop {
            let tag = match self.mode {
                Mode::Thinking => THINK_END,
                Mode::Content => TOOL_START,
                Mode::Tool => TOOL_END,
            };
            let Some(at) = self.buffer.find(tag) else {
                if self.mode != Mode::Tool {
                    // Keep back anything that might turn into the tag, and trailing space.
                    let safe = self.buffer.len() - partial_suffix(&self.buffer, tag);
                    let end = self.buffer[..safe].trim_end().len();
                    self.emit(end, &mut out);
                }
                return out;
            };
            match self.mode {
                Mode::Thinking | Mode::Content => {
                    let end = self.buffer[..at].trim_end().len();
                    self.emit(end, &mut out);
                    let skip = self.buffer.find(tag).map_or(0, |i| i + tag.len());
                    self.buffer.drain(..skip);
                    self.mode = if self.mode == Mode::Thinking {
                        Mode::Content
                    } else {
                        Mode::Tool
                    };
                }
                Mode::Tool => {
                    let body = self.buffer[..at].to_string();
                    self.buffer.drain(..at + tag.len());
                    out.push(parse_tool_call(&body, &self.tools).unwrap_or_else(|| {
                        Delta::Content(format!("{TOOL_START}{body}{TOOL_END}"))
                    }));
                    self.mode = Mode::Content;
                }
            }
            self.started = false;
        }
    }

    /// Call once when generation ends, to release what was held back.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        if self.mode == Mode::Tool {
            // Cut off inside a tool call: show it rather than lose it.
            self.buffer.insert_str(0, TOOL_START);
            self.mode = Mode::Content;
        }
        let end = self.buffer.trim_end().len();
        self.emit(end, &mut out);
        self.buffer.clear();
        out
    }

    fn emit(&mut self, end: usize, out: &mut Vec<Delta>) {
        if end == 0 {
            return;
        }
        let mut text: String = self.buffer.drain(..end).collect();
        if !self.started {
            text = text.trim_start().to_string();
        }
        if text.is_empty() {
            return;
        }
        self.started = true;
        out.push(match self.mode {
            Mode::Thinking => Delta::Reasoning(text),
            _ => Delta::Content(text),
        });
    }
}

/// Length of the longest end of `text` that is the beginning of `tag`.
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| text.ends_with(&tag[..n]))
        .unwrap_or(0)
}

fn parse_tool_call(body: &str, tools: &[Json]) -> Option<Delta> {
    let rest = body.trim().strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim().to_string();
    let schema = tools.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        (function.get("name")?.as_str()? == name)
            .then(|| function.get("parameters")?.get("properties"))?
    });

    let mut arguments = Map::new();
    while let Some(at) = rest.find("<parameter=") {
        let (key, after) = rest[at + "<parameter=".len()..].split_once('>')?;
        let (value, next) = after.split_once("</parameter>")?;
        // The format puts one newline on each side of the value; keep any others.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let kind = schema.and_then(|s| s.get(key)?.get("type")?.as_str());
        arguments.insert(key.to_string(), typed_value(value, kind));
        rest = next;
    }
    Some(Delta::ToolCall {
        name,
        arguments: Json::Object(arguments).to_string(),
    })
}

/// Everything arrives as text; turn it into the type the tool asked for.
fn typed_value(value: &str, kind: Option<&str>) -> Json {
    let text = || Json::String(value.to_string());
    match kind {
        Some("string") => text(),
        Some("boolean") => match value.trim() {
            "true" | "True" => Json::Bool(true),
            "false" | "False" => Json::Bool(false),
            _ => text(),
        },
        _ => serde_json::from_str(value.trim()).unwrap_or_else(|_| text()),
    }
}

/// Cuts the text at the first stop string, holding back anything that might become one.
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// Returns the text that is safe to use and whether a stop string was found.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s)).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let keep = self
            .stops
            .iter()
            .map(|stop| {
                stop.char_indices()
                    .skip(1)
                    .map(|(i, _)| i)
                    .filter(|&i| self.held.ends_with(&stop[..i]))
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let rest = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, rest), false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Feeds the text in pieces of `size` characters and joins neighbouring deltas.
    fn parse(thinking: bool, tools: Vec<Json>, text: &str, size: usize) -> Vec<Delta> {
        let mut parser = Parser::new(thinking, tools);
        let chars: Vec<char> = text.chars().collect();
        let mut all = Vec::new();
        for piece in chars.chunks(size) {
            all.extend(parser.push(&piece.iter().collect::<String>()));
        }
        all.extend(parser.finish());
        let mut merged: Vec<Delta> = Vec::new();
        for delta in all {
            match (merged.last_mut(), delta) {
                (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) => a.push_str(&b),
                (Some(Delta::Content(a)), Delta::Content(b)) => a.push_str(&b),
                (_, delta) => merged.push(delta),
            }
        }
        merged
    }

    #[test]
    fn splits_thinking_answer_and_tool_call_at_any_chunk_size() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "write", "parameters":
            {"type": "object", "properties": {"path": {"type": "string"},
             "text": {"type": "string"}, "line": {"type": "integer"}}}}}),
        ];
        let text = "Plan it.\n</think>\n\nI will write a < b.\n\n<tool_call>\n<function=write>\n\
                    <parameter=path>\n1.py\n</parameter>\n<parameter=text>\n    x = 1\n\n</parameter>\n\
                    <parameter=line>\n7\n</parameter>\n</function>\n</tool_call>";
        for size in [1, 3, 7, 1000] {
            let got = parse(true, tools.clone(), text, size);
            assert_eq!(got[0], Delta::Reasoning("Plan it.".into()), "size {size}");
            assert_eq!(
                got[1],
                Delta::Content("I will write a < b.".into()),
                "size {size}"
            );
            let Delta::ToolCall { name, arguments } = &got[2] else {
                panic!("no tool call at size {size}: {got:?}");
            };
            assert_eq!(name, "write");
            assert_eq!(
                serde_json::from_str::<Json>(arguments).unwrap(),
                json!({"path": "1.py", "text": "    x = 1\n", "line": 7})
            );
            assert_eq!(got.len(), 3, "size {size}: {got:?}");
        }
    }

    #[test]
    fn unfinished_tool_call_is_shown_as_text() {
        let got = parse(false, vec![], "<tool_call>\n<function=x>", 4);
        assert_eq!(
            got,
            vec![Delta::Content("<tool_call>\n<function=x>".into())]
        );
    }

    #[test]
    fn stop_string_split_across_pieces() {
        let mut filter = StopFilter::new(vec!["END".into()]);
        assert_eq!(filter.push("hello E"), ("hello ".into(), false));
        assert_eq!(filter.push("ND more"), (String::new(), true));
    }
}
