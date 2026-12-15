from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from prepare_hf_medcalc_bench import (
    DEFAULT_DATASET_ID,
    DEFAULT_OUTPUT_ROOT,
    build_default_output_path,
    convert_rows,
    maybe_sample,
    resolve_dataset_revision,
    resolve_local_output_root,
)
from run_medcalc_bench_free_text import (
    build_adjudication_prompt,
    build_open_book_bodhi_pass1_prompt,
    build_prompt,
    build_results_dir,
    build_semantic_gate_candidate_prompt,
    candidate_agreement_signal,
    choose_consensus_candidate,
    create_summary_report,
    detect_selective_gate_risk,
    execute_method,
    extract_answer_segment,
    extract_answer_numeric,
    has_uncertainty_signal,
    call_model,
    parse_candidate_prediction,
    truncate_words,
    parse_verifier_output,
    score_prediction,
    select_icl_example,
    summarize_candidate_consensus,
)
from tool_calculators import (
    TOOL_STATUS_COMPUTED,
    compute_tool_answer,
    has_tool_calculator,
    required_variable_names,
)


def test_convert_rows_maps_hf_fields_to_normalized_schema():
    rows = [
        {
            "Row Number": 1,
            "Note ID": "pmc-1",
            "Patient Note": "Patient note text",
            "Question": "What is the value?",
            "Relevant Entities": "{'age': [16, 'years']}",
            "Ground Truth Answer": "141.0403",
            "Lower Limit": "133.98828",
            "Upper Limit": "148.09232",
            "Ground Truth Explanation": "Explanation text",
            "Calculator Name": "Creatinine Clearance",
            "Category": "lab test",
            "Output Type": "decimal",
            "Note Type": "Extracted",
        }
    ]

    assert convert_rows(rows) == [
        {
            "id": "pmc-1:1",
            "case_text": "Patient note text",
            "question": "What is the value?",
            "relevant_entities": "{'age': [16, 'years']}",
            "ground_truth_answer": "141.0403",
            "lower_limit": "133.98828",
            "upper_limit": "148.09232",
            "ground_truth_explanation": "Explanation text",
            "calculator_name": "Creatinine Clearance",
            "category": "lab test",
            "output_type": "decimal",
            "note_type": "Extracted",
        }
    ]


def test_maybe_sample_is_deterministic():
    rows = [{"id": str(i)} for i in range(10)]
    assert maybe_sample(rows, 3, 11) == maybe_sample(rows, 3, 11)


def test_build_default_output_path_includes_split_and_sampling():
    path = build_default_output_path("test", 5, 9)
    assert path == Path("datasets/generated/medcalc_bench/test_n5_seed9.csv")


# --- local-dataset output isolation (issue #175) ----------------------------

def test_build_default_output_path_namespaces_by_local_dataset_directory(tmp_path):
    local = tmp_path / "riskqa"
    local.mkdir()
    path = build_default_output_path("test", 0, 42, dataset_id=str(local))
    assert path == Path("datasets/generated/riskqa/test_all.csv")


def test_resolve_local_output_root_derives_a_root_from_the_directory_name(tmp_path):
    local = tmp_path / "riskqa"
    local.mkdir()
    assert resolve_local_output_root(DEFAULT_DATASET_ID, None) == DEFAULT_OUTPUT_ROOT
    assert resolve_local_output_root(str(local), None) == f"output/experiments/{local.name}"


def test_resolve_local_output_root_refuses_the_medcalc_default_for_a_local_dataset(tmp_path):
    local = tmp_path / "riskqa"
    local.mkdir()
    with pytest.raises(ValueError, match="refusing"):
        resolve_local_output_root(str(local), DEFAULT_OUTPUT_ROOT)


def test_resolve_local_output_root_honours_an_explicit_distinct_root(tmp_path):
    local = tmp_path / "riskqa"
    local.mkdir()
    assert resolve_local_output_root(str(local), "output/experiments/riskqa_custom") == \
        "output/experiments/riskqa_custom"
    # A Hub dataset id is never validated against the default, explicit or not.
    assert resolve_local_output_root(DEFAULT_DATASET_ID, DEFAULT_OUTPUT_ROOT) == DEFAULT_OUTPUT_ROOT


def test_resolve_dataset_revision_is_null_for_a_local_dataset_and_unchanged_for_the_hub(tmp_path):
    local = tmp_path / "riskqa"
    local.mkdir()
    assert resolve_dataset_revision(DEFAULT_DATASET_ID, "abc123") == "abc123"
    assert resolve_dataset_revision(str(local), "abc123") is None


def test_build_results_dir_includes_method():
    path = build_results_dir("output/experiments/medcalc_bench", "test", "huggingface_local", "zero_shot_cot", "model/name", 5, 9)
    assert path == Path(
        "output/experiments/medcalc_bench/test/huggingface_local/free_text/zero_shot_cot/model_name/n5_seed9"
    )


def test_score_prediction_uses_numeric_interval():
    result = score_prediction(
        raw_prediction="Final answer: 141.04 mL/min",
        output_type="decimal",
        ground_truth_answer="141.0403",
        lower_limit="133.98828",
        upper_limit="148.09232",
    )

    assert result.is_correct is True
    assert result.scoring_mode == "numeric_interval"
    assert result.parsed_prediction == "141.04"


def test_score_prediction_uses_numeric_exact_when_bounds_missing():
    result = score_prediction(
        raw_prediction="79.333330",
        output_type="decimal",
        ground_truth_answer="79.33333",
        lower_limit="",
        upper_limit="",
    )

    assert result.is_correct is True
    assert result.scoring_mode == "numeric_exact"


def test_score_prediction_handles_date_exact_match():
    result = score_prediction(
        raw_prediction="January 2, 2024",
        output_type="date",
        ground_truth_answer="2024-01-02",
        lower_limit="",
        upper_limit="",
    )

    assert result.is_correct is True
    assert result.scoring_mode == "date_exact"


def test_extract_answer_numeric_ignores_trailing_unit_number():
    parsed = extract_answer_numeric("75 mL/min/1.73 m²")
    assert parsed is not None
    assert str(parsed) == "75"


def test_extract_answer_numeric_prefers_final_answer_segment():
    parsed = extract_answer_numeric("Range 70 to 80. Final answer: 75 mL/min/1.73 m²")
    assert parsed is not None
    assert str(parsed) == "75"


def test_extract_answer_segment_handles_chat_style_answer():
    assert (
        extract_answer_segment("The answer is Glanzmann's thrombasthenia")
        == "Glanzmann's thrombasthenia"
    )


def test_select_icl_example_is_deterministic():
    examples = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert select_icl_example(examples, example_id=None, seed=11) == select_icl_example(
        examples,
        example_id=None,
        seed=11,
    )


def test_select_icl_example_excludes_current_row():
    examples = [{"id": "a"}, {"id": "b"}]
    selected = select_icl_example(
        examples,
        example_id=None,
        seed=0,
        exclude_ids=["a"],
    )
    assert selected == {"id": "b"}


def test_build_prompt_one_shot_includes_worked_example():
    example = {
        "id": "demo-1",
        "case_text": "Example note",
        "question": "Example question",
        "relevant_entities": "",
        "ground_truth_explanation": "Example reasoning",
        "ground_truth_answer": "42",
    }
    prompt = build_prompt(
        method="one_shot_cot",
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
        icl_example=example,
    )

    assert "Worked example:" in prompt
    assert "Final answer: 42" in prompt
    assert "Now solve the real case." in prompt


def _patient_note_word_counts(prompt: str) -> list[int]:
    counts = []
    for part in prompt.split("Patient note:\n")[1:]:
        note = part.split("\n\nQuestion:", 1)[0]
        counts.append(len(note.split()))
    return counts


def test_build_prompt_one_shot_patient_note_respects_one_shot_case_words():
    example = {
        "id": "demo-1",
        "case_text": " ".join(f"ex{i}" for i in range(40)),
        "question": "Example question",
        "relevant_entities": "",
        "ground_truth_explanation": "Example reasoning",
        "ground_truth_answer": "42",
    }
    long_note = " ".join(f"word{i}" for i in range(300))
    prompt_120 = build_prompt(
        method="one_shot_cot",
        case_text=long_note,
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
        icl_example=example,
        one_shot_case_words=120,
    )
    prompt_250 = build_prompt(
        method="one_shot_cot",
        case_text=long_note,
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
        icl_example=example,
        one_shot_case_words=250,
    )

    example_120, real_120 = _patient_note_word_counts(prompt_120)
    example_250, real_250 = _patient_note_word_counts(prompt_250)
    assert example_120 == 24
    assert example_250 == 24
    assert real_120 == 120
    assert real_250 == 250


def test_build_prompt_bodhi_one_shot_includes_worked_example():
    example = {
        "id": "demo-1",
        "case_text": "Example note",
        "question": "Example question",
        "relevant_entities": "",
        "ground_truth_explanation": "Example reasoning",
        "ground_truth_answer": "42",
    }
    prompt = build_prompt(
        method="medcalc_bodhi_one_shot_cot",
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
        icl_example=example,
    )

    assert "Worked example:" in prompt
    assert "Final answer: 42" in prompt
    assert "Now solve the real case." in prompt
    assert "Reasoning:" in prompt


def test_build_prompt_bodhi_zero_shot_uses_cot_without_worked_example():
    prompt = build_prompt(
        method="medcalc_bodhi_zero_shot_cot",
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
    )

    assert "Reasoning:" in prompt
    assert "Worked example:" not in prompt


def test_build_prompt_selective_gate_uses_compact_direct_instruction():
    prompt = build_prompt(
        method="medcalc_selective_semantic_gate",
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
    )

    assert "Return only the final answer with no explanation." in prompt
    assert "Reasoning:" not in prompt


def test_build_prompt_semantic_gate_uses_compact_direct_instruction():
    prompt = build_prompt(
        method="medcalc_semantic_gate",
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
    )

    assert "Return only the final answer with no explanation." in prompt
    assert "Reasoning:" not in prompt


def test_semantic_gate_candidate_prompt_is_entity_first_and_gold_free():
    prompt = build_semantic_gate_candidate_prompt(
        case_text="Patient note text",
        question="What is the value?",
        output_type="decimal",
        relevant_entities="{'age': [70, 'years']}",
        max_case_words=250,
        approach_index=0,
    )

    assert prompt.index("Question:") < prompt.index("Relevant entities:")
    assert prompt.index("Relevant entities:") < prompt.index("Patient note:")
    assert "Ground Truth" not in prompt
    assert "Final answer:" in prompt
    assert "Reasoning:" not in prompt


def test_semantic_gate_candidate_prompts_use_distinct_bounded_approaches():
    prompts = [
        build_semantic_gate_candidate_prompt(
            case_text="Patient note text",
            question="What is the value?",
            output_type="decimal",
            relevant_entities="{'age': [70, 'years']}",
            max_case_words=250,
            approach_index=index,
        )
        for index in range(3)
    ]

    assert len(set(prompts)) == 3
    assert max(len(prompt.split()) for prompt in prompts) < 80


def test_adjudication_prompt_uses_concise_candidate_summaries():
    long_raw = " ".join(["token"] * 80)
    prompt = build_adjudication_prompt(
        case_text="Real note",
        question="Real question",
        output_type="decimal",
        relevant_entities="",
        max_case_words=250,
        candidates=[
            parse_candidate_prediction(f"Final answer: 75 {long_raw}", "decimal"),
            parse_candidate_prediction("Final answer: 80", "decimal"),
        ],
        calculator_name="Wells Score",
        category="risk",
    )

    assert "Candidate 1 parsed answer: 75" in prompt
    assert "Candidate 1 raw excerpt:" in prompt
    assert "Calculator: Wells Score" in prompt
    assert prompt.index("Question:") < prompt.index("Patient note:")
    assert prompt.count("token") < 80


def test_choose_consensus_candidate_returns_majority_numeric_answer():
    candidates = [
        parse_candidate_prediction("Final answer: 75 mL/min/1.73 m²", "decimal"),
        parse_candidate_prediction("75", "decimal"),
        parse_candidate_prediction("Final answer: 80", "decimal"),
    ]
    consensus = choose_consensus_candidate(candidates)
    assert consensus is not None
    assert consensus.normalized_prediction == "75"


def test_summarize_candidate_consensus_reports_margin_and_spread():
    candidates = [
        parse_candidate_prediction("Final answer: 75.0", "decimal"),
        parse_candidate_prediction("75", "decimal"),
        parse_candidate_prediction("Final answer: 80", "decimal"),
    ]

    summary = summarize_candidate_consensus(candidates)

    assert summary["candidate_parse_count"] == 3
    assert summary["candidate_unique_count"] == 2
    assert summary["candidate_consensus_margin"] == 1
    assert summary["candidate_numeric_spread"] == "5"


def test_candidate_agreement_signal_triggers_on_disagreement():
    candidates = [
        parse_candidate_prediction("Final answer: 75", "decimal"),
        parse_candidate_prediction("Final answer: 80", "decimal"),
        parse_candidate_prediction("Final answer: 75", "decimal"),
    ]

    assert candidate_agreement_signal(candidates) is True


def test_has_uncertainty_signal_detects_hedge_and_missing_final_answer():
    assert has_uncertainty_signal("I am not sure, maybe 75") is True
    assert has_uncertainty_signal("Final answer: 75") is False


def test_has_uncertainty_signal_ignores_likely_in_reasoning_when_final_answer_is_stable():
    assert (
        has_uncertainty_signal("This likely reflects the expected value.\nFinal answer: 75")
        is False
    )


def test_parse_verifier_output_handles_structured_response():
    result = parse_verifier_output(
        "Label: supported\nRisk: 0.20\nRationale: The note supports the value.",
        0.5,
    )

    assert result.label == "supported"
    assert result.signal_triggered is False
    assert result.risk_score == 0.2


def test_call_model_falls_back_to_max_completion_tokens():
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if "max_tokens" in kwargs:
                raise Exception(
                    "Unsupported parameter: 'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead."
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content="Final answer: 75"))
                ]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    result = call_model(
        client=client,
        model="future-chat-model",
        prompt="Question",
        retry_attempts=1,
        retry_delay=0,
        temperature=0.0,
        max_tokens=8,
    )

    assert result == "Final answer: 75"
    assert "max_tokens" in calls[0]
    assert calls[1]["max_completion_tokens"] == 8


def test_call_model_uses_gpt5_chat_parameter_shape():
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content="Final answer: 75"))
                ]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    result = call_model(
        client=client,
        model="gpt-5-mini",
        prompt="Question",
        retry_attempts=1,
        retry_delay=0,
        temperature=0.7,
        max_tokens=8,
    )

    assert result == "Final answer: 75"
    assert len(calls) == 1
    assert "max_tokens" not in calls[0]
    assert calls[0]["max_completion_tokens"] == 8
    assert "temperature" not in calls[0]


def test_execute_method_semantic_gate_uses_distinct_candidate_prompts(monkeypatch):
    call_prompts = []
    responses = iter(["Final answer: 75", "75", "Final answer: 80"])

    def fake_call_model(**kwargs):
        call_prompts.append(kwargs["prompt"])
        return next(responses)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="medcalc_semantic_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-semantic-1",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "{'age': [70, 'years']}",
        "calculator_name": "Demo calculator",
        "category": "risk",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.metadata["selection_source"] == "candidate_consensus"
    assert result.metadata["candidate_parse_count"] == 3
    assert result.metadata["candidate_unique_count"] == 2
    assert result.metadata["candidate_consensus_margin"] == 1
    assert result.metadata["llm_call_count"] == 3
    assert len(call_prompts) == 3
    assert len(set(call_prompts)) == 3
    assert all("Reasoning:" not in prompt for prompt in call_prompts)


def test_execute_method_direct_records_analysis_telemetry(monkeypatch):
    call_prompts = []

    def fake_call_model(**kwargs):
        call_prompts.append(kwargs["prompt"])
        return "Final answer: 75"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="direct",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
    )
    row = {
        "id": "demo-direct-1",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "{'age': [70, 'years']}",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.metadata["selection_source"] == "single_pass"
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["prompt_token_proxy"] > 0
    assert result.metadata["completion_token_proxy"] == 3
    assert len(result.metadata["primary_prompt_hash"]) == 64
    assert result.metadata["candidate_parse_count"] == 1
    assert result.metadata["candidate_prompt_hashes"] == "[]"
    assert result.metadata["adjudication_prompt_token_proxy"] == 0


def test_execute_method_uncertainty_gate_uses_guided_retry(monkeypatch):
    call_prompts = []
    responses = iter(
        [
            "Final answer: 75",
            "Final answer: 75",
            "Final answer: 75",
            "Maybe 75",
            "Label: supported\nRisk: 0.00\nRationale: Supported by the note.",
            "Final answer: 75",
        ]
    )

    def fake_call_model(**kwargs):
        call_prompts.append(kwargs["prompt"])
        return next(responses)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="medcalc_uncertainty_consistency_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-1",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 75"
    assert result.metadata["selection_source"] == "guided_retry"
    assert result.metadata["retry_invoked"] is True
    assert result.metadata["adjudication_invoked"] is False
    assert result.metadata["signal_count"] == 1
    assert result.metadata["bodhi_wrapper"] is False
    assert result.metadata["bodhi_base_method"] == ""
    assert "Revise the answer carefully" in call_prompts[-1]


def test_execute_method_bodhi_zero_shot_records_wrapper_metadata(monkeypatch):
    responses = iter(
        [
            "Final answer: 75",
            "Final answer: 75",
            "Final answer: 75",
            "Final answer: 75",
            "Label: supported\nRisk: 0.00\nRationale: Supported by the note.",
        ]
    )

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )

    args = SimpleNamespace(
        method="medcalc_bodhi_zero_shot_cot",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-bodhi-zs",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.metadata["bodhi_wrapper"] is True
    assert result.metadata["bodhi_base_method"] == "zero_shot_cot"
    assert result.metadata["selection_source"] == "baseline_generator"
    assert result.metadata["llm_call_count"] == 5
    assert result.metadata["prompt_token_proxy"] > 0


def test_execute_method_bodhi_one_shot_records_icl_and_uses_worked_example(monkeypatch):
    call_prompts = []
    responses = iter(
        [
            "Final answer: 75",
            "Final answer: 75",
            "Final answer: 75",
            "Final answer: 75",
            "Label: supported\nRisk: 0.00\nRationale: Supported by the note.",
        ]
    )

    def fake_call_model(**kwargs):
        call_prompts.append(kwargs["prompt"])
        return next(responses)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="medcalc_bodhi_one_shot_cot",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "demo-bodhi-1s",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note",
            "question": "Example question",
            "relevant_entities": "",
            "ground_truth_explanation": "Example reasoning",
            "ground_truth_answer": "42",
        }
    ]

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert result.metadata["bodhi_wrapper"] is True
    assert result.metadata["bodhi_base_method"] == "one_shot_cot"
    assert result.metadata["icl_example_id"] == "example-1"
    assert "Worked example:" in call_prompts[0]
    assert "Ground Truth" not in "\n\n".join(call_prompts)


def test_execute_method_uncertainty_gate_uses_adjudication(monkeypatch):
    responses = iter(
        [
            "Final answer: 75",
            "Final answer: 80",
            "Final answer: 90",
            "Final answer: 75",
            "Label: unsupported\nRisk: 0.90\nRationale: Candidate values conflict.",
            "Final answer: 80",
        ]
    )

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )

    args = SimpleNamespace(
        method="medcalc_uncertainty_consistency_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-2",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 80"
    assert result.metadata["selection_source"] == "adjudication"
    assert result.metadata["adjudication_invoked"] is True
    assert result.metadata["signal_count"] >= 2


def test_execute_method_uncertainty_gate_stable_path_keeps_verified_baseline(monkeypatch):
    responses = iter(
        [
            "Final answer: 80",
            "Final answer: 80",
            "Final answer: 80",
            "Final answer: 75",
            "Label: supported\nRisk: 0.00\nRationale: Supported by the note.",
        ]
    )

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )

    args = SimpleNamespace(
        method="medcalc_uncertainty_consistency_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=128,
        verifier_risk_threshold=0.5,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-3",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 75"
    assert result.metadata["selection_source"] == "baseline_generator"
    assert result.metadata["gate_triggered"] is False


def test_candidate_agreement_signal_is_neutral_for_single_candidate():
    candidate = parse_candidate_prediction("Final answer: 75", "decimal")
    assert candidate_agreement_signal([candidate]) is False


def test_selective_gate_risk_detects_numeric_parse_failure():
    parsed = parse_candidate_prediction("I cannot determine this value", "decimal")

    assert (
        detect_selective_gate_risk(
            raw_prediction="I cannot determine this value",
            parsed=parsed,
            output_type="decimal",
            risk_policy="balanced",
        )
        == "uncertain_answer"
    )


def test_execute_method_selective_gate_stable_path_uses_one_call(monkeypatch):
    calls = []

    def fake_call_model(**kwargs):
        calls.append(kwargs)
        return "75"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="medcalc_selective_semantic_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        selective_gate_max_tokens=96,
        selective_gate_risk_policy="balanced",
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-selective-1",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "75"
    assert result.metadata["selection_source"] == "primary_stable"
    assert result.metadata["selective_gate_triggered"] is False
    assert result.metadata["llm_call_count"] == 1
    assert len(calls) == 1


def test_execute_method_selective_gate_risky_path_uses_revision(monkeypatch):
    responses = iter(["I cannot determine this value", "Final answer: 75"])

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )

    args = SimpleNamespace(
        method="medcalc_selective_semantic_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        selective_gate_max_tokens=96,
        selective_gate_risk_policy="balanced",
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-selective-2",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 75"
    assert result.metadata["selection_source"] == "selective_revision"
    assert result.metadata["selective_gate_triggered"] is True
    assert result.metadata["second_pass_invoked"] is True
    assert result.metadata["llm_call_count"] == 2


def test_execute_method_selective_gate_falls_back_to_primary_when_revision_unparsed(monkeypatch):
    responses = iter(["Final answer: 75 and maybe 80", "Still unclear"])

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )

    args = SimpleNamespace(
        method="medcalc_selective_semantic_gate",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        selective_gate_max_tokens=96,
        selective_gate_risk_policy="balanced",
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-selective-3",
        "case_text": "Patient note text",
        "question": "What is the value?",
        "output_type": "decimal",
        "relevant_entities": "",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 75 and maybe 80"


def test_execute_method_tool_verified_computes_without_pass2(monkeypatch):
    calls = []
    pass1 = (
        '{"calculator": "Body Mass Index (BMI)", "variables": ['
        '{"name": "weight kg", "value": "80", "unit": "kg", "missing": false, "ambiguous": false},'
        '{"name": "height cm", "value": "180", "unit": "cm", "missing": false, "ambiguous": false}'
        '], "confidence": "HIGH", "flags": []}'
    )

    def fake_call_model(**kwargs):
        calls.append(kwargs["prompt"])
        return pass1

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)

    args = SimpleNamespace(
        method="medcalc_bodhi_tool_verified",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        icl_example_id=None,
        icl_seed=42,
    )
    row = {
        "id": "demo-tool-1",
        "case_text": "Weight 80 kg. Height 180 cm.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "",
        "calculator_name": "Body Mass Index (BMI)",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 24.69"
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.metadata["tool_supported"] is True
    assert result.metadata["llm_call_count"] == 1
    assert len(calls) == 1


def test_execute_method_tool_verified_falls_back_when_unsupported(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: calls.append(kwargs) or "Final answer: 75",
    )

    args = SimpleNamespace(
        method="medcalc_bodhi_tool_verified",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        icl_example_id=None,
        icl_seed=42,
        tool_fallback="llm",
    )
    row = {
        "id": "demo-tool-fallback",
        "case_text": "Patient note text",
        "question": "What is the score?",
        "output_type": "decimal",
        "relevant_entities": "",
        "calculator_name": "Unknown Calculator XYZ",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert result.raw_prediction == "Final answer: 75"
    assert result.metadata["selection_source"] == "tool_fallback_bodhi_two_pass"
    assert result.metadata["tool_supported"] is False
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["abstained"] is False
    assert len(calls) == 1


def test_tool_verified_prompt_keeps_crcl_inputs_when_formula_and_entities_are_suppressed(monkeypatch):
    prompts = []
    pass1 = '{"calculator":"Creatinine Clearance (Cockcroft-Gault)","variables":[' \
        '{"name":"age","value":"50","unit":"years","missing":false,"ambiguous":false},' \
        '{"name":"height","value":"165","unit":"cm","missing":false,"ambiguous":false},' \
        '{"name":"weight","value":"60","unit":"kg","missing":false,"ambiguous":false},' \
        '{"name":"serum creatinine","value":"1","unit":"mg/dL","missing":false,"ambiguous":false},' \
        '{"name":"sex","value":"Female","unit":"","missing":false,"ambiguous":false}' \
        '],"confidence":"HIGH","flags":[]}'

    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: prompts.append(kwargs["prompt"]) or pass1,
    )
    args = SimpleNamespace(
        method="medcalc_bodhi_tool_verified", max_case_words=250,
        retry_attempts=1, retry_delay=0, max_tokens=128,
        entity_mode="none", suppress_formula=True, tool_fallback="abstain",
    )
    row = {
        "case_text": "50-year-old female, 165 cm, 60 kg, creatinine 1 mg/dL.",
        "question": "Calculate CrCl.", "output_type": "decimal",
        "relevant_entities": "", "calculator_name": "Creatinine Clearance (Cockcroft-Gault)",
    }
    result = execute_method(client=object(), model="demo", row=row, args=args, icl_examples=None)
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.metadata["abstained"] is False
    assert all(name in prompts[0] for name in ("age", "height", "weight", "sex", "serum creatinine"))
    assert "Formula:" not in prompts[0]


def test_summary_report_includes_selective_gate_metrics():
    import pandas as pd

    report = create_summary_report(
        pd.DataFrame(
            [
                {
                    "is_correct": True,
                    "output_type": "decimal",
                    "parsed_prediction": "75",
                    "scoring_mode": "numeric_exact",
                    "failure_reason": "",
                    "selection_source": "primary_stable",
                    "category": "risk",
                    "calculator_name": "Demo calculator",
                    "note_type": "Extracted",
                    "selective_gate_triggered": False,
                    "llm_call_count": 1,
                    "prompt_token_proxy": 10,
                    "completion_token_proxy": 2,
                },
                {
                    "is_correct": False,
                    "output_type": "decimal",
                    "parsed_prediction": "",
                    "scoring_mode": "numeric_parse_failed",
                    "failure_reason": "numeric_parse_failed",
                    "selection_source": "selective_revision",
                    "category": "risk",
                    "calculator_name": "Demo calculator",
                    "note_type": "Extracted",
                    "selective_gate_triggered": True,
                    "llm_call_count": 2,
                    "prompt_token_proxy": 20,
                    "completion_token_proxy": 4,
                },
            ]
        ),
        split="test",
        provider="huggingface_local",
        model="demo",
        method="medcalc_selective_semantic_gate",
        runtime_seconds=1.0,
    )

    assert report["metrics"]["gate_trigger_rate"] == 0.5
    assert report["metrics"]["average_call_count"] == 1.5
    assert report["metrics"]["average_prompt_token_proxy"] == 15.0
    assert report["metrics"]["average_completion_token_proxy"] == 3.0
    assert report["metrics"]["accuracy_by_selection_source"]["primary_stable"] == 1.0
    assert report["metrics"]["accuracy_by_category"]["risk"] == 0.5
    assert report["metrics"]["accuracy_by_note_type"]["Extracted"] == 0.5


def test_summary_report_includes_router_rates():
    import pandas as pd

    report = create_summary_report(
        pd.DataFrame(
            [
                {
                    "is_correct": True,
                    "output_type": "decimal",
                    "parsed_prediction": "75",
                    "scoring_mode": "numeric_exact",
                    "failure_reason": "",
                    "selection_source": "router_tool_computed",
                    "tool_status": "computed",
                    "router_disagreement_triggered": True,
                    "routed_to_tool": True,
                },
                {
                    "is_correct": False,
                    "output_type": "decimal",
                    "parsed_prediction": "70",
                    "scoring_mode": "numeric_interval",
                    "failure_reason": "outside_tolerance",
                    "selection_source": "router_native_consensus",
                    "tool_status": "not_routed",
                    "router_disagreement_triggered": False,
                    "routed_to_tool": False,
                },
            ]
        ),
        split="test",
        provider="openai",
        model="demo",
        method="medcalc_tool_router",
        runtime_seconds=1.0,
    )

    assert report["metrics"]["tool_computed_rate"] == 0.5
    assert report["metrics"]["router_disagreement_rate"] == 0.5
    assert report["metrics"]["router_delegation_rate"] == 0.5


# --- New method imports ---
from run_medcalc_bench_free_text import (
    build_open_book_prompt,
    build_bodhi_pass1_prompt,
    build_bodhi_pass2_prompt,
    parse_bodhi_pass1_json,
    OPEN_BOOK_METHODS,
    REAL_BODHI_TWO_PASS_METHODS,
    TOOL_VERIFIED_BODHI_METHODS,
    OPEN_BOOK_BODHI_METHODS,
    VALID_METHODS,
)
from calculator_formulas import CALCULATOR_FORMULAS, canonical_formula_name, get_formula


def test_calculator_formulas_has_dataset_coverage():
    assert len(CALCULATOR_FORMULAS) >= 55


def test_get_formula_returns_string_for_known_calculator():
    result = get_formula("CURB-65 Score")
    assert isinstance(result, str) and len(result) > 0


def test_get_formula_uses_dataset_aliases():
    assert "CURB-65" in get_formula("CURB-65 Score for Pneumonia Severity")
    assert canonical_formula_name("Wells' Criteria for DVT") == "Wells Criteria for DVT"
    assert "GCS" in get_formula("Glasgow Coma Score (GCS)")


def test_get_formula_returns_empty_for_unknown():
    assert get_formula("Unknown Calculator XYZ") == ""


def test_canonical_name_matched_rejects_substring_fallback():
    from calculator_formulas import canonical_name_matched, canonical_formula_name

    assert canonical_name_matched("CURB-65 Score") is True
    # A name that only hits the loose containment fallback is not a match.
    loose = canonical_formula_name("Score")
    if loose:
        assert canonical_name_matched("Score") is False


def test_build_open_book_prompt_contains_formula():
    prompt = build_open_book_prompt(
        case_text="Patient is a 70-year-old male.",
        question="What is the CURB-65 score?",
        output_type="integer",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score",
    )
    assert "CURB-65" in prompt
    assert "Reasoning:" in prompt


def test_build_open_book_prompt_no_formula_for_unknown_calculator():
    prompt = build_open_book_prompt(
        case_text="Patient is a 70-year-old male.",
        question="What is the score?",
        output_type="integer",
        relevant_entities="",
        max_case_words=250,
        calculator_name="Unknown Calculator XYZ",
    )
    assert "Calculator formula:" not in prompt


def test_build_bodhi_pass1_prompt_structure():
    prompt = build_bodhi_pass1_prompt(
        case_text="Patient note text",
        question="What is the value?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score",
    )
    assert "JSON:" in prompt
    assert "calculator" in prompt
    assert "confidence" in prompt
    assert "Formula:" not in prompt


def test_build_open_book_bodhi_pass1_prompt_contains_formula_alias():
    prompt = build_open_book_bodhi_pass1_prompt(
        case_text="Patient is short of breath.",
        question="What is the CURB-65 score?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score for Pneumonia Severity",
    )
    assert "Formula" in prompt
    assert "CURB-65" in prompt


def test_build_bodhi_pass2_prompt_uses_pass1_analysis():
    mock_analysis = '{"calculator": "CURB-65", "confidence": "HIGH", "variables": []}'
    prompt = build_bodhi_pass2_prompt(
        case_text="Patient note text",
        question="What is the value?",
        output_type="integer",
        relevant_entities="",
        max_case_words=250,
        pass1_analysis=mock_analysis,
    )
    assert mock_analysis in prompt
    assert "Final answer:" in prompt


def test_parse_bodhi_pass1_json_valid():
    raw = '{"calculator": "CURB-65", "variables": [], "confidence": "HIGH", "flags": []}'
    result = parse_bodhi_pass1_json(raw)
    assert isinstance(result, dict)
    assert "calculator" in result
    assert result["schema_valid"] is False


def test_parse_bodhi_pass1_json_invalid_returns_empty():
    result = parse_bodhi_pass1_json("this is not json at all !!!")
    assert result == {}


def test_parse_bodhi_pass1_json_extracts_from_surrounding_text():
    raw = 'Some text\n{"calculator": "CURB-65"}\nmore text'
    result = parse_bodhi_pass1_json(raw)
    assert result["calculator"] == "CURB-65"


def test_new_methods_in_valid_methods():
    assert "medcalc_open_book" in VALID_METHODS
    assert "medcalc_bodhi_real_two_pass" in VALID_METHODS
    assert "medcalc_bodhi_tool_verified" in VALID_METHODS
    assert "medcalc_open_book_bodhi" in VALID_METHODS


def test_open_book_methods_set():
    assert "medcalc_open_book" in OPEN_BOOK_METHODS


def test_real_bodhi_two_pass_methods_set():
    assert "medcalc_bodhi_real_two_pass" in REAL_BODHI_TWO_PASS_METHODS


def test_open_book_bodhi_methods_set():
    assert "medcalc_open_book_bodhi" in OPEN_BOOK_BODHI_METHODS


def test_tool_verified_bodhi_methods_set():
    assert "medcalc_bodhi_tool_verified" in TOOL_VERIFIED_BODHI_METHODS


def test_compute_tool_answer_bmi():
    result = compute_tool_answer(
        "Body Mass Index (BMI)",
        {
            "variables": [
                {"name": "weight kg", "value": "80", "unit": "kg"},
                {"name": "height cm", "value": "180", "unit": "cm"},
            ]
        },
    )
    assert result.answer == "24.69"
    assert has_tool_calculator("Body Mass Index (BMI)") is True


def test_entity_mode_gold_preserves_prechange_one_shot_prompt_hash(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **_kwargs: "Final answer: 68",
    )
    args = SimpleNamespace(
        method="one_shot_cot",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        icl_example_id="example-1",
        icl_seed=42,
        entity_mode="gold",
        suppress_formula=False,
        tool_fallback="llm",
    )
    row = {
        "id": "real-1",
        "case_text": "Patient age 60 with value 8.",
        "question": "What is the score?",
        "output_type": "integer",
        "relevant_entities": "{'age': [60, 'years'], 'value': 8}",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example patient age 50 with value 7.",
            "question": "What is the score?",
            "relevant_entities": "{'age': [50, 'years'], 'value': 7}",
            "ground_truth_explanation": "Add the supplied values.",
            "ground_truth_answer": "57",
        }
    ]

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert result.metadata["primary_prompt_hash"] == (
        "ccf7cb86fa02584b4cb41a2754eb3a5032df9b81321734afeeb1c05baeee3e20"
    )


def test_entity_mode_none_removes_entities_from_case_and_icl(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return "Final answer: 68"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="one_shot_cot",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        icl_example_id="example-1",
        icl_seed=42,
        entity_mode="none",
        suppress_formula=False,
        tool_fallback="llm",
    )
    row = {
        "id": "real-1",
        "case_text": "Patient age 60 with value 8.",
        "question": "What is the score?",
        "output_type": "integer",
        "relevant_entities": "{'SECRET_REAL_ENTITY': 8}",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example patient age 50 with value 7.",
            "question": "What is the score?",
            "relevant_entities": "{'SECRET_ICL_ENTITY': 7}",
            "ground_truth_explanation": "Extract and add the values.",
            "ground_truth_answer": "57",
        }
    ]

    execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert len(prompts) == 1
    assert "Relevant entities:" not in prompts[0]
    assert "SECRET_REAL_ENTITY" not in prompts[0]
    assert "SECRET_ICL_ENTITY" not in prompts[0]


def test_suppress_formula_removes_formula_from_open_book_execution(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return "Final answer: 24.69"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_open_book",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        entity_mode="gold",
        suppress_formula=True,
        tool_fallback="llm",
    )
    row = {
        "id": "bmi-1",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'weight': [80, 'kg'], 'height': [180, 'cm']}",
        "calculator_name": "Body Mass Index (BMI)",
    }

    execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert len(prompts) == 1
    assert "Calculator formula:" not in prompts[0]
    assert "Relevant entities:" in prompts[0]


def test_suppress_formula_open_book_bodhi_does_not_claim_formula_is_present():
    prompt = build_open_book_bodhi_pass1_prompt(
        case_text="Patient weighs 80 kg and is 180 cm tall.",
        question="What is the BMI?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="Body Mass Index (BMI)",
        suppress_formula=True,
    )

    assert "Formula:" not in prompt
    assert "The full calculator formula is provided below" not in prompt
    assert "Using the formula above" not in prompt
    assert "infer the required variables from the patient note" in prompt


def test_tool_fallback_abstain_makes_no_second_llm_call(monkeypatch):
    calls = []

    def fake_call_model(**kwargs):
        calls.append(kwargs["prompt"])
        return '{"variables": [], "confidence": "LOW"}'

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.has_tool_calculator",
        lambda _name: False,
    )
    args = SimpleNamespace(
        method="medcalc_bodhi_tool_verified",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        entity_mode="none",
        suppress_formula=False,
        tool_fallback="abstain",
    )
    row = {
        "id": "unsupported-1",
        "case_text": "Patient note.",
        "question": "What is the score?",
        "output_type": "decimal",
        "relevant_entities": "{'gold': 1}",
        "calculator_name": "Unsupported Calculator",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert len(calls) == 0
    assert result.raw_prediction == ""
    assert result.metadata["llm_call_count"] == 0
    assert result.metadata["selection_source"] == "tool_abstained_unsupported"
    assert result.metadata["abstained"] is True


def test_required_variable_names_exposes_solver_contract():
    assert required_variable_names("Body Mass Index (BMI)") == ("weight", "height")
    assert required_variable_names("Fractional Excretion of Sodium (FENa)") == (
        "urine sodium",
        "serum creatinine",
        "serum sodium",
        "urine creatinine",
    )
    assert required_variable_names("Not a supported calculator") == ()


def test_tool_extract_solve_is_entity_and_formula_free(monkeypatch):
    prompts = []
    max_token_values = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        max_token_values.append(kwargs["max_tokens"])
        return (
            '{"variables": ['
            '{"name": "weight", "value": 80, "unit": "kg", '
            '"missing": false, "ambiguous": false}, '
            '{"name": "height", "value": 180, "unit": "cm", '
            '"missing": false, "ambiguous": false}], '
            '"confidence": "HIGH"}'
        )

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_extract_solve",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        entity_mode="gold",
        suppress_formula=False,
        tool_fallback="llm",
    )
    row = {
        "id": "bmi-a5",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'SHOULD_NOT_LEAK': [80, 'kg']}",
        "calculator_name": "Body Mass Index (BMI)",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert len(prompts) == 1
    assert "Relevant entities:" not in prompts[0]
    assert "SHOULD_NOT_LEAK" not in prompts[0]
    assert "Formula:" not in prompts[0]
    assert "- weight" in prompts[0]
    assert "- height" in prompts[0]
    assert max_token_values == [512]
    assert result.normalized_prediction == "24.69"
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["entity_mode"] == "none"
    assert result.metadata["suppress_formula"] is True


def test_tool_extract_solve_keeps_labs_past_the_open_book_word_limit(monkeypatch):
    prompts = []
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: prompts.append(kwargs["prompt"])
        or (
            '{"variables": ['
            '{"name": "urine sodium", "value": "95", "unit": "mEq/L", '
            '"missing": false, "ambiguous": false}, '
            '{"name": "serum creatinine", "value": "1.98", "unit": "mg/dL", '
            '"missing": false, "ambiguous": false}, '
            '{"name": "serum sodium", "value": "133", "unit": "mEq/L", '
            '"missing": false, "ambiguous": false}, '
            '{"name": "urine creatinine", "value": "111.12", "unit": "mg/dL", '
            '"missing": false, "ambiguous": false}], '
            '"confidence": "HIGH"}'
        ),
    )
    args = SimpleNamespace(
        method="medcalc_tool_extract_solve",
        max_case_words=250,
        tool_extraction_max_case_words=0,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
    )
    late_labs = (
        "Urinary levels of sodium/potassium/chloride (Na/K/Cl) were "
        "95/73.2/47mEq/L, and urinary creatinine measured 111.12mg/dL."
    )
    # 260 words of padding so the labs sit past the OS/OB 250-word cut.
    case_text = ("History padding. " * 130) + late_labs
    assert "111.12" not in truncate_words(case_text, 250)
    row = {
        "id": "fena-late-labs",
        "case_text": case_text,
        "question": "What is the FENa?",
        "output_type": "decimal",
        "relevant_entities": "",
        "calculator_name": "Fractional Excretion of Sodium (FENa)",
    }
    result = execute_method(
        client=object(), model="demo", row=row, args=args, icl_examples=None
    )
    assert "111.12" in prompts[0]
    assert "95/73.2/47" in prompts[0]
    assert result.metadata["tool_extraction_max_case_words"] == 0


def test_tool_extract_solve_abstains_without_llm_fallback(monkeypatch):
    calls = []

    def fake_call_model(**kwargs):
        calls.append(kwargs["prompt"])
        return "not valid JSON"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_extract_solve",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
    )
    row = {
        "id": "bmi-a5-failure",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'weight': [80, 'kg'], 'height': [180, 'cm']}",
        "calculator_name": "Body Mass Index (BMI)",
    }

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=None,
    )

    assert len(calls) == 1
    assert result.raw_prediction == ""
    assert result.metadata["tool_status"] == "extraction_invalid"
    assert result.metadata["selection_source"] == "tool_abstained"
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["abstained"] is True


def test_tool_extract_solve_abstains_on_marked_missing_variable(monkeypatch):
    calls = []

    def fake_call_model(**kwargs):
        calls.append(kwargs["prompt"])
        return (
            '{"variables": [{"name": "weight", "value": "80", '
            '"missing": true, "ambiguous": false}, '
            '{"name": "height", "value": "180", '
            '"missing": false, "ambiguous": false}], "confidence": "LOW"}'
        )

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_extract_solve",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
    )
    row = {
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "calculator_name": "Body Mass Index (BMI)",
    }

    result = execute_method(client=object(), model="demo", row=row, args=args, icl_examples=None)

    assert len(calls) == 1
    assert result.raw_prediction == ""
    assert result.metadata["tool_status"] == "extraction_invalid"
    assert result.metadata["abstained"] is True


def test_tool_router_keeps_entity_free_consensus_without_delegation(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return "Final answer: 24.69"

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_router",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        num_candidates=3,
        candidate_temperature=0.7,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "bmi-router-stable",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'SHOULD_NOT_LEAK': 80}",
        "calculator_name": "Body Mass Index (BMI)",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note with weight 70 kg and height 170 cm.",
            "question": "What is the BMI?",
            "relevant_entities": "{'ICL_SHOULD_NOT_LEAK': 70}",
            "ground_truth_explanation": "Calculate BMI from the note.",
            "ground_truth_answer": "24.22",
        }
    ]

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert len(prompts) == 3
    assert all("Relevant entities:" not in prompt for prompt in prompts)
    assert result.normalized_prediction == "24.69"
    assert result.metadata["routed_to_tool"] is False
    assert result.metadata["router_disagreement_triggered"] is False
    assert result.metadata["selection_source"] == "router_native_consensus"
    assert result.metadata["llm_call_count"] == 3
    assert result.metadata["tool_status"] == "not_routed"


def test_tool_router_delegates_once_on_disagreement(monkeypatch):
    prompts = []
    responses = iter(
        [
            "Final answer: 20",
            "Final answer: 21",
            "Final answer: 20",
            (
                '{"variables": ['
                '{"name": "weight", "value": 80, "unit": "kg", '
                '"missing": false, "ambiguous": false}, '
                '{"name": "height", "value": 180, "unit": "cm", '
                '"missing": false, "ambiguous": false}], '
                '"confidence": "HIGH"}'
            ),
        ]
    )

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return next(responses)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_router",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        tool_extraction_max_tokens=512,
        num_candidates=3,
        candidate_temperature=0.7,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "bmi-router-disagreement",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'SHOULD_NOT_LEAK': 80}",
        "calculator_name": "Body Mass Index (BMI)",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note with weight 70 kg and height 170 cm.",
            "question": "What is the BMI?",
            "relevant_entities": "{'ICL_SHOULD_NOT_LEAK': 70}",
            "ground_truth_explanation": "Calculate BMI from the note.",
            "ground_truth_answer": "24.22",
        }
    ]

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert len(prompts) == 4
    assert all("Relevant entities:" not in prompt for prompt in prompts)
    assert "Formula:" not in prompts[-1]
    assert "deterministic solver requires" in prompts[-1]
    assert result.normalized_prediction == "24.69"
    assert result.metadata["routed_to_tool"] is True
    assert result.metadata["router_disagreement_triggered"] is True
    assert result.metadata["selection_source"] == "router_tool_computed"
    assert result.metadata["candidate_unique_count"] == 2
    assert result.metadata["llm_call_count"] == 4
    assert result.metadata["tool_status"] == "computed"


def test_tool_router_abstains_when_routed_extraction_fails(monkeypatch):
    responses = iter(
        [
            "Final answer: 20",
            "Final answer: 21",
            "Final answer: 20",
            "not valid JSON",
        ]
    )
    calls = []

    def fake_call_model(**kwargs):
        calls.append(kwargs["prompt"])
        return next(responses)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    args = SimpleNamespace(
        method="medcalc_tool_router",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        num_candidates=3,
        candidate_temperature=0.7,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "bmi-router-failure",
        "case_text": "Patient weighs 80 kg and is 180 cm tall.",
        "question": "What is the BMI?",
        "output_type": "decimal",
        "relevant_entities": "{'weight': 80}",
        "calculator_name": "Body Mass Index (BMI)",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note.",
            "question": "What is the BMI?",
            "relevant_entities": "{'weight': 70}",
            "ground_truth_explanation": "Calculate BMI.",
            "ground_truth_answer": "24.22",
        }
    ]

    result = execute_method(
        client=object(),
        model="demo",
        row=row,
        args=args,
        icl_examples=examples,
    )

    assert len(calls) == 4
    assert result.raw_prediction == ""
    assert result.metadata["routed_to_tool"] is True
    assert result.metadata["selection_source"] == "router_tool_abstained"
    assert result.metadata["tool_status"] == "extraction_invalid"
    assert result.metadata["llm_call_count"] == 4
    assert result.metadata["abstained"] is True


def test_tool_router_distinguishes_split_majority_from_no_majority_when_unsupported(monkeypatch):
    # Regression: both cases used to collapse onto the same
    # "router_native_tool_unsupported" label, hiding whether a real majority
    # existed among the disagreeing candidates.
    responses = iter(["Final answer: 20", "Final answer: 20", "Final answer: 21"])
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )
    args = SimpleNamespace(
        method="medcalc_tool_router",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        num_candidates=3,
        candidate_temperature=0.7,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "cci-router-split-majority",
        "case_text": "Patient has diabetes and CHF.",
        "question": "What is the CCI score?",
        "output_type": "decimal",
        "relevant_entities": "{'diabetes': True}",
        "calculator_name": "Charlson Comorbidity Index (CCI)",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note.",
            "question": "What is the CCI score?",
            "relevant_entities": "{'diabetes': True}",
            "ground_truth_explanation": "Sum comorbidity weights.",
            "ground_truth_answer": "2",
        }
    ]

    result = execute_method(
        client=object(), model="demo", row=row, args=args, icl_examples=examples
    )

    assert result.metadata["routed_to_tool"] is False
    assert result.metadata["router_disagreement_triggered"] is True
    assert result.metadata["selection_source"] == "router_native_tool_unsupported"


def test_tool_router_labels_true_no_majority_when_unsupported(monkeypatch):
    responses = iter(["Final answer: 20", "Final answer: 21", "Final answer: 22"])
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: next(responses),
    )
    args = SimpleNamespace(
        method="medcalc_tool_router",
        max_case_words=250,
        retry_attempts=1,
        retry_delay=0,
        max_tokens=128,
        num_candidates=3,
        candidate_temperature=0.7,
        icl_example_id="example-1",
        icl_seed=42,
    )
    row = {
        "id": "cci-router-no-majority",
        "case_text": "Patient has diabetes and CHF.",
        "question": "What is the CCI score?",
        "output_type": "decimal",
        "relevant_entities": "{'diabetes': True}",
        "calculator_name": "Charlson Comorbidity Index (CCI)",
    }
    examples = [
        {
            "id": "example-1",
            "case_text": "Example note.",
            "question": "What is the CCI score?",
            "relevant_entities": "{'diabetes': True}",
            "ground_truth_explanation": "Sum comorbidity weights.",
            "ground_truth_answer": "2",
        }
    ]

    result = execute_method(
        client=object(), model="demo", row=row, args=args, icl_examples=examples
    )

    assert result.metadata["routed_to_tool"] is False
    assert result.metadata["router_disagreement_triggered"] is True
    assert result.metadata["selection_source"] == "router_native_tool_unsupported_no_majority"


def test_tool_computed_rate_metric_reads_the_shared_status_constant():
    # Regression: tool_computed_rate and every successful ToolComputation
    # used to each hardcode their own "computed" literal independently
    # (medcalc_tool_extract_solve had a third copy). Pin them all to
    # tool_calculators.TOOL_STATUS_COMPUTED so a future calculator or method
    # can't silently drift from what the metric actually counts.
    import pandas as pd

    from run_medcalc_bench_free_text import create_summary_report

    assert (
        compute_tool_answer(
            "Body Mass Index (BMI)",
            {"variables": [{"name": "weight", "value": 80, "unit": "kg"},
                            {"name": "height", "value": 180, "unit": "cm"}]},
        ).status
        == TOOL_STATUS_COMPUTED
    )

    report = create_summary_report(
        pd.DataFrame(
            [
                {"is_correct": True, "output_type": "decimal", "parsed_prediction": "1",
                 "scoring_mode": "numeric_exact", "failure_reason": "",
                 "tool_status": TOOL_STATUS_COMPUTED, "selection_source": "tool_computed"},
                {"is_correct": False, "output_type": "decimal", "parsed_prediction": "0",
                 "scoring_mode": "numeric_exact", "failure_reason": "outside_tolerance",
                 "tool_status": "extraction_invalid", "selection_source": "tool_abstained"},
            ]
        ),
        split="test",
        provider="openai",
        model="demo",
        method="medcalc_tool_extract_solve",
        runtime_seconds=1.0,
    )
    assert report["metrics"]["tool_computed_rate"] == 0.5


def test_tool_calculator_contracts_match_solver_inputs():
    assert required_variable_names("Creatinine Clearance (Cockcroft-Gault)") == (
        "age", "weight", "height", "serum creatinine", "sex"
    )
    assert required_variable_names("Free Water Deficit") == (
        "age", "weight", "sodium", "sex"
    )
    delta_variables = [
        {"name": "sodium", "value": 140},
        {"name": "chloride", "value": 100},
        {"name": "bicarbonate", "value": 20},
    ]
    assert compute_tool_answer("Delta Gap", {"variables": delta_variables}).answer == "8"
    assert compute_tool_answer("Delta Ratio", {"variables": delta_variables}).answer == "2"
    conflicting_delta_variables = delta_variables + [{"name": "anion gap", "value": 10}]
    assert compute_tool_answer("Delta Gap", {"variables": conflicting_delta_variables}).answer == "8"
    assert compute_tool_answer("Delta Ratio", {"variables": conflicting_delta_variables}).answer == "2"
    qtc_variables = [
        {"name": "QT interval", "value": 490, "unit": "msec"},
        {
            "name": "RR interval or heart rate",
            "value": 73,
            "unit": "bpm",
        },
    ]
    assert (
        compute_tool_answer(
            "QTc Bazett Calculator",
            {"variables": qtc_variables},
        ).answer
        == "540.5"
    )
    qtc_prompt = build_open_book_bodhi_pass1_prompt(
        case_text="Heart rate is 73 bpm and QT is 490 msec.",
        question="What is QTc?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="QTc Bazett Calculator",
        suppress_formula=True,
        required_variables=required_variable_names("QTc Bazett Calculator"),
    )
    assert (
        "one of: RR interval OR heart rate "
        "(output only the selected name exactly)"
    ) in qtc_prompt
    assert compute_tool_answer(
        "Creatinine Clearance (Cockcroft-Gault)",
        {"variables": [
            {"name": "age", "value": 40}, {"name": "weight", "value": 70},
            {"name": "height", "value": 170, "unit": "cm"},
            {"name": "serum creatinine", "value": 1}, {"name": "sex", "value": "female"},
        ]},
    ).answer == "72.53"


def test_build_open_book_bodhi_pass1_prompt_contains_formula():
    prompt = build_open_book_bodhi_pass1_prompt(
        case_text="Patient is a 70-year-old male with confusion.",
        question="What is the CURB-65 score?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score",
    )
    assert "Formula" in prompt
    assert "JSON" in prompt
    assert "confidence" in prompt.lower()


def test_build_open_book_bodhi_pass1_prompt_unknown_calculator():
    prompt = build_open_book_bodhi_pass1_prompt(
        case_text="Patient note.",
        question="What is the score?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="Completely Unknown Calculator",
    )
    assert "Completely Unknown Calculator" in prompt
    assert "JSON" in prompt


def test_open_book_bodhi_pass1_prompt_differs_from_closed_book():
    open_book = build_open_book_bodhi_pass1_prompt(
        case_text="Patient note.",
        question="Score?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score",
    )
    closed_book = build_bodhi_pass1_prompt(
        case_text="Patient note.",
        question="Score?",
        relevant_entities="",
        max_case_words=250,
        calculator_name="CURB-65 Score",
    )
    assert open_book != closed_book
    assert "The full calculator formula is provided below" in open_book
    assert "The full calculator formula is provided below" not in closed_book


def test_warn_if_predictions_look_truncated_flags_a_gutted_run():
    """A run can exit 0 with a full CSV and still be worthless.

    gpt-5-nano one_shot_cot seed 42 came back 100% empty at 0.00% accuracy and
    was averaged into a reported per-condition mean, because an empty prediction
    scores as an ordinary wrong answer.
    """
    import pandas as pd
    from run_medcalc_bench_free_text import warn_if_predictions_look_truncated

    df = pd.DataFrame({"raw_prediction": ["", "", "", ""]})
    message = warn_if_predictions_look_truncated(
        df, model="gpt-5-nano", method="one_shot_cot", max_tokens=192
    )
    assert message is not None
    assert "100.0%" in message
    assert "max_tokens=192" in message


def test_warn_if_predictions_look_truncated_stays_quiet_on_a_healthy_run():
    import pandas as pd
    from run_medcalc_bench_free_text import warn_if_predictions_look_truncated

    df = pd.DataFrame({"raw_prediction": ["3"] * 99 + [""]})
    assert warn_if_predictions_look_truncated(
        df, model="gpt-4.1-nano", method="one_shot_cot", max_tokens=4096
    ) is None
