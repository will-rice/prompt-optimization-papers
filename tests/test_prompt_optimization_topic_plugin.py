import json
from pathlib import Path

import pytest

from papers_pipeline.config import TopicConfig
from papers_pipeline.models import Paper
from papers_pipeline.topics import TopicDecision, build_topic_gate
from topic_plugin import (
    CORE_PAPERS,
    SIMILARITY_THRESHOLD,
    accept_topic,
    core_embeddings,
    keyword_decision,
)

GATE_PAPERS = json.loads(
    (Path(__file__).parent / "fixtures" / "topic_gate_papers.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize(
    ("title", "abstract", "decision"),
    [
        (
            'Automatic Prompt Optimization with "Gradient Descent" and Beam Search',
            (
                "Natural language gradients edit the prompt. Tasks include jailbreak"
                " detection."
            ),
            TopicDecision(True, "accepted by title"),
        ),
        (
            "RLPrompt: Optimizing Discrete Text Prompts with Reinforcement Learning",
            "Unlike soft prompt tuning, the optimized prompts are discrete tokens.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning",
            "A reflective optimizer evolves the prompts of compound AI systems.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "Large Language Models Are Human-Level Prompt Engineers",
            "We propose Automatic Prompt Engineer (APE) for instruction generation.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "Large Language Models as Optimizers",
            (
                "We propose OPRO, which describes the optimization task in natural"
                " language. Prompts optimized by OPRO outperform human-designed ones."
            ),
            TopicDecision(True, "accepted by abstract"),
        ),
        (
            "Query-Dependent Prompt Evaluation and Optimization with Offline Inverse RL",
            (
                "Prompt optimization is costly online; offline prompt optimization"
                " learns a reward model from existing data."
            ),
            TopicDecision(True, "accepted by abstract"),
        ),
        (
            (
                "Optimizing Instructions and Demonstrations for Multi-Stage Language"
                " Model Programs"
            ),
            "We optimize the free-form instructions of each module.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "A Large-Scale Dataset and Citation Intent Classification in Turkish",
            "Prompts were tuned with DSPy for a classification baseline.",
            TopicDecision(False, "missing prompt optimization signal"),
        ),
        (
            "ATT3D: Amortized Text-to-3D Object Synthesis",
            (
                "Unlike per-prompt optimization, we amortize prompt optimization across"
                " many text prompts."
            ),
            TopicDecision(False, "title matched excluded term: text-to-3d"),
        ),
        (
            "Learning from Hard Prompts: Difficulty-aware Advantage Amplification",
            "Hard prompts are the most difficult training examples.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "In-context Examples Selection for Machine Translation",
            "Unlike prompt optimization, we select demonstrations by similarity.",
            TopicDecision(False, "missing prompt optimization signal"),
        ),
        (
            "Learning to Prompt for Continual Learning",
            (
                "Learnable prompt vectors are optimized; we optimize the prompts to"
                " instruct the model."
            ),
            TopicDecision(False, "matched excluded term: learnable prompt"),
        ),
        (
            "Be a Multitude to Itself: A Prompt Evolution Framework for Red Teaming",
            "Prompt evolution finds prompts that elicit unsafe outputs.",
            TopicDecision(False, "title matched excluded term: red team"),
        ),
        (
            (
                "Self-Prompt SAM: Medical Image Segmentation via Automatic Prompt SAM"
                " Adaptation"
            ),
            "Point and box prompts are generated automatically.",
            TopicDecision(False, "title matched excluded term: sam"),
        ),
        (
            "GePA*SE: Generalized Edge-Based Parallel A* for Slow Evaluations",
            "A parallel search algorithm for planning.",
            TopicDecision(False, "missing prompt optimization signal"),
        ),
        (
            "Constraining new physics with SModelS version 2",
            "Prompt search strategies for long-lived particles.",
            TopicDecision(False, "missing prompt optimization signal"),
        ),
        (
            "Structured Teams of Agents for Prompt Optimization",
            "Agents with distinct roles critique and rewrite the prompt.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "Microsoft PromptWizard: Task-Aware Prompt Optimization",
            "PromptWizard refines instructions and in-context examples.",
            TopicDecision(True, "accepted by title"),
        ),
        (
            "Large Language Models as Optimizers",
            (
                "Structured teams of LLM agents perform prompt optimization; the"
                " optimized prompts beat Microsoft's prompt optimization baseline."
            ),
            TopicDecision(True, "accepted by abstract"),
        ),
    ],
)
def test_keyword_decision_applies_prompt_optimization_rule(
    paper: Paper, title: str, abstract: str, decision: TopicDecision
) -> None:
    candidate = paper.model_copy(update={"title": title, "abstract": abstract})

    assert keyword_decision(candidate) == decision


PROMPT_ENHANCER_TITLE = (
    "Prune to Expand: Training Prompt Enhancers with Less to Imitate"
)
PROMPT_ENHANCER_ABSTRACT = (
    "Prompt enhancement (PE) refines concise user prompts into detailed"
    " descriptions to improve the compositional aesthetics of generated images"
    " while preserving user intent."
)
TEXT_ABSTRACT = "We optimize the instructions an LLM follows on reasoning tasks."


@pytest.mark.parametrize(
    ("abstract", "categories", "decision"),
    [
        (
            PROMPT_ENHANCER_ABSTRACT,
            ("cs.CV",),
            TopicDecision(False, "image category cs.CV, vision term count 1"),
        ),
        (
            PROMPT_ENHANCER_ABSTRACT,
            ("cs.AI", "cs.CV"),
            TopicDecision(False, "image category cs.CV, vision term count 1"),
        ),
        (
            TEXT_ABSTRACT,
            ("cs.CV",),
            TopicDecision(False, "image category cs.CV, vision term count 0"),
        ),
        (
            PROMPT_ENHANCER_ABSTRACT + " Images from a diffusion model are scored.",
            ("cs.AI",),
            TopicDecision(False, "vision term count 3, first: images"),
        ),
        (
            PROMPT_ENHANCER_ABSTRACT,
            ("cs.AI", "cs.CL"),
            TopicDecision(True, "accepted by title"),
        ),
        (TEXT_ABSTRACT, ("cs.CV", "cs.LG"), TopicDecision(True, "accepted by title")),
    ],
)
def test_keyword_decision_rejects_prompts_for_image_models(
    paper: Paper, abstract: str, categories: tuple[str, ...], decision: TopicDecision
) -> None:
    """Prompt-titled papers for image models are rejected whatever the category order.

    Stored categories are sorted, so cs.CV is one signal by membership: with a
    vision term, or as the only category. Three vision terms reject without it.
    One term in a text-model paper is a side application, as in core papers.
    """
    candidate = paper.model_copy(
        update={
            "title": PROMPT_ENHANCER_TITLE,
            "abstract": abstract,
            "categories": categories,
        }
    )

    assert keyword_decision(candidate) == decision


def test_every_core_paper_passes_the_keyword_rule(paper: Paper) -> None:
    core = json.loads(CORE_PAPERS.read_text(encoding="utf-8"))

    rejected = [
        entry["name"]
        for entry in core
        if not keyword_decision(
            paper.model_copy(
                update={"title": entry["title"], "abstract": entry["abstract"]}
            )
        ).accepted
    ]

    assert rejected == []


def test_every_core_paper_clears_the_threshold_against_the_others() -> None:
    similarity = core_embeddings() @ core_embeddings().T
    similarity[range(len(similarity)), range(len(similarity))] = 0

    assert similarity.max(axis=1).min() >= SIMILARITY_THRESHOLD


@pytest.mark.parametrize(
    ("fixture", "decision"),
    [
        ("on_topic", TopicDecision(True, "accepted by title")),
        (
            "off_topic",
            TopicDecision(False, "similarity to core papers 0.40 below threshold"),
        ),
    ],
)
def test_accept_topic_gates_on_similarity_to_core_papers(
    paper: Paper, fixture: str, decision: TopicDecision
) -> None:
    entry = GATE_PAPERS[fixture]
    candidate = paper.model_copy(
        update={"title": entry["title"], "abstract": entry["abstract"]}
    )

    assert keyword_decision(candidate).accepted
    assert accept_topic(candidate) == decision


def test_papers_yml_plugin_reference_builds_repository_gate(paper: Paper) -> None:
    gate = build_topic_gate(TopicConfig(plugin="topic_plugin:accept_topic"))
    entry = GATE_PAPERS["on_topic"]
    candidate = paper.model_copy(
        update={"title": entry["title"], "abstract": entry["abstract"]}
    )

    assert gate(candidate) == TopicDecision(True, "accepted by title")
