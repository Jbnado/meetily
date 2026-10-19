// assistant/jev.rs
//
// Question detection with TypeSafe Jev (System One model): typed yes/no judgments
// with probabilities, fast enough to run on every partial transcript.

use serde::Deserialize;
use serde_json::json;

const JEV_URL: &str = "https://api.typesafe.ai/v1/systemone";
const JEV_MODEL: &str = "jev-latest";

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct QuestionCheck {
    /// Probability the current utterance asks something someone should answer
    pub is_question: f32,
    /// Probability the (possibly unfinished) question is already clear enough to answer
    pub answerable_now: f32,
}

#[derive(Debug, Deserialize)]
struct JevResponse {
    answers: JevAnswers,
}

#[derive(Debug, Deserialize)]
struct JevAnswers {
    is_question: JevNoul,
    answerable_now: JevNoul,
}

#[derive(Debug, Deserialize)]
struct JevNoul {
    noul: f32,
}

fn request_body(recent_transcript: &str, current_utterance: &str) -> serde_json::Value {
    json!({
        "model": JEV_MODEL,
        "state": {
            "recent_transcript": recent_transcript,
            "current_utterance": current_utterance,
        },
        "questions": {
            "is_question": {
                "type": "noul",
                "instructions": "In this live work meeting transcript (Brazilian Portuguese, may be unfinished), is `current_utterance` a question, doubt, or request for information that someone in the meeting is expected to answer?",
                "criteria": {
                    "true": "It asks something, expresses a doubt, or requests an explanation or opinion.",
                    "false": "It is a statement, an instruction, small talk, filler, or a rhetorical tag like \"né?\" that does not ask for an answer."
                }
            },
            "answerable_now": {
                "type": "noul",
                "instructions": "Even if `current_utterance` is unfinished, is what is being asked already clear enough that a knowledgeable assistant could start answering it, using `recent_transcript` for context?",
                "criteria": {
                    "true": "The topic and what is being asked are identifiable.",
                    "false": "The key part of the question is still missing."
                }
            }
        }
    })
}

pub async fn check_question(
    client: &reqwest::Client,
    api_key: &str,
    recent_transcript: &str,
    current_utterance: &str,
) -> Result<QuestionCheck, String> {
    let response = client
        .post(JEV_URL)
        .bearer_auth(api_key)
        .json(&request_body(recent_transcript, current_utterance))
        .send()
        .await
        .map_err(|e| format!("Jev request failed: {}", e))?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(format!("Jev returned {}: {}", status, body));
    }

    let parsed: JevResponse = response
        .json()
        .await
        .map_err(|e| format!("Invalid Jev response: {}", e))?;
    Ok(QuestionCheck {
        is_question: parsed.answers.is_question.noul,
        answerable_now: parsed.answers.answerable_now.noul,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_noul_answers() {
        let body = r#"{"model":"jev-1.13.0","answers":{"is_question":{"type":"noul","noul":0.91},"answerable_now":{"type":"noul","noul":0.57}},"usage":{"input_tokens":449,"output_tokens":40}}"#;
        let parsed: JevResponse = serde_json::from_str(body).unwrap();
        assert_eq!(parsed.answers.is_question.noul, 0.91);
        assert_eq!(parsed.answers.answerable_now.noul, 0.57);
    }

    #[test]
    fn noul_criteria_use_true_false_keys() {
        let body = request_body("a", "b");
        let criteria = &body["questions"]["is_question"]["criteria"];
        assert!(criteria["true"].is_string() && criteria["false"].is_string());
    }
}
