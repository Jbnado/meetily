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
                // Every true here costs a Claude call, so only questions it can answer
                // pass. Measured on a real call plus extra cases: 2/34 wrong vs 9/27
                // with a plain "is it a question?" criteria.
                "instructions": "`current_utterance` comes from a live work meeting in Brazilian Portuguese, transcribed automatically (it may be unfinished or garbled). The user has an assistant that whispers short answers, and it can see the whole meeting transcript. Should the assistant answer `current_utterance`?",
                "criteria": {
                    "true": "It asks for information the assistant could know: a knowledge question (technical, factual, how-to, comparison or recommendation), or a question about facts, numbers, names, dates or decisions of this meeting or the subject being discussed.",
                    "false": "Anything else: statements, comments, reactions, instructions or requests to act (\"faz essa pergunta aí\", \"compartilha a tela\"), greetings and small talk (\"tudo bem?\", \"tá me ouvindo?\"), scheduling, asking someone what they want, prefer or decide, questions about a person's own work, status or plans, rhetorical tags like \"né?\", comments about the assistant, recording or transcription, and text that is garbled, meaningless or in another language."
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
