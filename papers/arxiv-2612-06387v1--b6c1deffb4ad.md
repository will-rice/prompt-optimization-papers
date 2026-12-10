---
identifier: arxiv:2612.06387v1
title: Unlabeled Prompt Optimization Through Multi-Agent Clustering of Execution Trajectories
authors:
  - Sean Paul Bergeron
  - Evgeny Livshits
  - Konstantin Berlin
published: "2026-12-03T18:27:22+00:00"
url: https://arxiv.org/abs/2612.06387v1
source: arxiv
doi: null
arxiv_id: 2612.06387v1
categories:
  - cs.AI
---

# Unlabeled Prompt Optimization Through Multi-Agent Clustering of Execution Trajectories

Sean Paul Bergeron Affiliation: Cisco AI Defense  
seaberge@cisco.com    Evgeny Livshits Affiliation: Cisco AI Defense  
elivshit@cisco.com    Konstantin Berlin Affiliation: Cisco AI Defense  
berlink@cisco.com

###### Abstract

Large language models (LLMs) are used in a growing number of
applications and systems, and they increasingly work on their own as
agents rather than as assistants that a person checks at each step. As
their use expands into more domains, task misalignment can affect a
growing range of critical systems, decisions, and actions.

Meta-prompting methods improve alignment and performance by optimizing a
_target instruction set_, the prompt or agent skill that an executor
model follows to perform a task. They primarily rely on individual
sample labels to specify the intended behavior and to guide revision.

Labeling samples by hand does not scale and becomes impractical when
inputs are long or complex. This limits the range of tasks a human can
reasonably supervise and leaves gaps in alignment for segments of the
data that are never labeled. Without proper alignment, an LLM may
produce outputs, or an agent take actions, that conflict with the task
requirements and negatively affect the systems that rely on them.

We introduce unlabeled prompt optimization (UPO), a meta-prompting
method that does not require any sample-level labels. Instead, a
reviewer adds feedback to patterns that cluster together samples with
similar trajectories produced by the executor model. The unit of review
shifts from a sample to a pattern. We evaluate UPO on six benchmarks
spanning classification, generation, and agentic tool use, with two
executor models from different model families, Claude Haiku 4.5 and
GPT-5.6 Luna, which are cost-effective and can be deployed at scale.
Across the six benchmarks, UPO achieves competitive performance compared
to state-of-the-art baselines while requiring up to 195$`\times`$ fewer
review units.

###### Index Terms: 

prompt optimization, meta-prompting, agent skills, execution trajectory
clustering, human-in-the-loop

## I Introduction

_Meta-prompting_ \[1\] methods improve task alignment and performance by
optimizing the instructions for a target model. We call the model that
executes task instructions the _executor_ and the instructions being
revised the _target instruction set_. The target instructions can be a
prompt or, when the executor is an agent, an _agent skill_, an
instruction document in the Agent Skills format \[2\]. Consistent
behavior often requires detailed instructions, because cases the
instructions leave unresolved are decided by the executor’s own priors
\[3\]. Detailed instructions must also perform well on the task
distribution the executor will see once deployed, which can be checked
only by running the executor on inputs across the distribution.

Meta-prompting optimizes the target instruction set against an alignment
signal. The most common alignment signal is a set of labeled examples.
Candidate instruction sets are scored on these examples, and the ones
that improve the score are kept \[4, 5, 6, 7, 8\]. Labeling individual
samples can be a time-intensive and mentally taxing activity. Labeling a
sample requires the annotator to analyze it, pick out the relevant
details, identify any relationships between the relevant details, and
finally apply the task criteria to produce a label. It can take minutes
to label a sample. For example, annotation for model output ranking was
found to take about 6 minutes per question and 7 minutes per response
pair in question-answering and in-context generation tasks, respectively
\[9, 10\]. This time constraint and finite annotator resources limit the
number of samples that can be picked from a distribution and labeled. A
limited labeling budget can leave edge cases unrepresented and leave
unverified gaps in the performance and behavior of an optimized
instruction set.

Instead of aligning meta-prompting through sample-level labels, we
introduce the _insight_ as a new unit for human review. An insight
clusters similar samples into a pattern and states how that pattern
should be handled. A _reviewer_ checks whether the insight matches their
intent for the task and can agree, disagree, or dismiss it. The insight
feedback guides instruction revision instead of individual sample
labels. A reviewer no longer needs to identify all the relevant details
in a sample and ascertain how to apply the task criteria. An insight
represents a decision point on how the task criteria should be defined
and interpreted. The reviewer is directly interacting with higher-level
concepts that a sample would only indirectly expose.

Unlabeled prompt optimization (UPO) fully automates the sample-level
analysis. All sample-level investigation work is delegated to AI agents.
Reviewers never have to read or interact with a sample in any form. The
agents cluster samples into insights, identify the critical decision
points that need review, and hand them off to reviewers for feedback.
Based on the insight feedback signal, agents also revise the instruction
set, mapping the feedback to instruction set changes. Current
state-of-the-art meta-prompting techniques also use agents and
LLM-driven pipelines to reflect on samples and revise the instruction
set. However, their agents depend on sample labels to guide the
reflection and evaluate the revisions to the instruction set. UPO agents
perform all analysis and optimization using only insight feedback as
guidance.

We make three main contributions:

- •
  We introduce insight feedback as a simpler alternative to sample
  labels for providing the alignment signal during prompt optimization.
- •
  We express the UPO workflow through four optimizer agent skills and a
  small set of basic tools, establishing a general framework for prompt
  optimization that can be ported to other agentic harnesses with
  similar capabilities.
- •
  We show that UPO reaches competitive performance across
  classification, generation, and agentic tool-use tasks for two
  different executor models while requiring up to 195$`\times`$ fewer
  review units than state-of-the-art meta-prompting baselines.

## II Related Work

### II-A Optimizing Against Sample Ground Truth

UPO automates prompt optimization using LLM agents. Similarly, most
meta-prompting methods automate aspects of prompt optimization using
agents and LLM-driven pipelines with variations in how they propose
candidates. EvoPrompt, AlphaEvolve, AdaEvolve, PromptWizard, and EvoX
use different kinds of evolutionary search to produce new candidates
\[5, 11, 12, 6, 13\]. The key step in UPO’s workflow is agentic
reflection over samples to cluster them into insights. GEPA and SkillOpt
similarly revise the instructions through LLM-driven reflection on
scored execution trajectories, which record how the executor handled
each sample \[8, 14\].

GEPA selects candidate instruction sets from a pool using Pareto-based
candidate sampling \[8\]. The selected candidate is executed on a
minibatch from the training split. The minibatch execution trajectories
and feedback derived from ground truth are sent to a reflective module
which proposes a new instruction set. If the new instruction set’s score
improves over that of the selected candidate on the minibatch, it is
evaluated on the full validation split and is added to the pool for the
next iteration.

SkillOpt functions like a deep-learning optimizer for instruction sets
\[14\]. In its forward pass, the current instruction set is executed on
a rollout batch from the training split and the execution trajectories
are collected. In its backward pass, the rollout batch is split into
success and failure minibatches determined relative to the ground truth.
Parallel optimizer models perform bounded text edits and merge them into
a candidate which is either accepted or rejected based on its score on
the validation split.

All of these LLM-driven meta-prompting methods require ground truth in
the form of labeled samples, reference answers, or verifiers, programs
that check whether an output satisfies the task, to evaluate and gate
their candidates. Verifiers cannot be defined for every task, and
annotating enough labels and reference answers is not a scalable or
robust process. There are inherent limitations to human review that
limit labeling budgets.

Cognitive load theory explains that working memory load increases along
with the number of elements that have to be processed together \[15\].
Working memory can only hold a few elements at once \[16\]. As the
complexity of the samples themselves or the task criteria increases,
labeling quality reaches a limit. Consider multiclass classification as
an example. Agreement between annotators falls as the number of label
classes they must keep in mind grows \[17\].

### II-B Attempts to Reduce the Labeling Burden

One line of research has experimented with replacing ground truth
assigned by human annotators with reviews by an LLM acting as a judge.
SPO, PrefPO, PDO, and UPA have the judge perform pairwise comparisons
between candidate outputs and use the judge’s preferences to revise or
select prompts \[18, 19, 20, 21\]. SSO clusters behavioral differences
between alternative skill executions on unlabeled samples and has an LLM
judge decide which behaviors to encourage and which revisions to accept
\[22\]. In these judge-driven methods, the judge’s preferences define
what counts as a better instruction set, so its biases carry into the
optimized instructions. This may or may not align with the desired
interpretation of the task. When comparing chatbot answers, LLM judges
showed clear biases toward certain response positions and more verbose
answers \[23\]. LLM judges have been shown to favor outputs from their
own model family in rubric-based evaluations \[24\]. In a study of
arena-style comparisons of model responses, LLM judges across several
different model families agreed more often with each other than with
human voters \[25\]. By submitting insights for human review, UPO
delegates as much of the work as possible to agents and still retains an
alignment signal that prevents optimization from collapsing on the model
preferences and priors.

### II-C Abstracting Human Feedback

Other methods share a similar conclusion to UPO that human review cannot
be entirely eliminated, so the number of review units has to be bounded
instead. Some methods reduce the number of review units by prioritizing
the most critical samples for review. At each round, APO selects the
prompt and response pair with the most uncertain score difference for
annotator review \[26\]. APOHF uses a model trained on past preference
comparisons to select candidate prompts and presents the resulting
responses for human review \[27\]. Other methods derive reusable
criteria from what an annotator reviews. In AutoLibra, the annotator
writes open-ended feedback on individual agent trajectories, and the
system clusters the behaviors that feedback describes into evaluation
metrics \[28\]. In spec learning, the annotator supplies a brief
instruction and about twenty preference pairs, and an LLM compiles them
into a natural-language system prompt automatically \[29\].

Although these methods reduce the number of review units an annotator
sees, annotators are still required to label individual samples. As
discussed in Section II-A, sample-level labeling has inherent
performance limitations. Promptimizer shifts the unit of review to
summaries of common failure patterns and the candidate prompts \[30\].
However, failures are identified relative to a set of ground-truth
sample labels assigned by the annotator.

UPO eliminates the need for sample-level annotation entirely. All review
is performed on the patterns identified to be the most critical by LLM
agents. Agents surface the most important decision points for human
review, as opposed to acting on them directly, ensuring proper
alignment. All instruction evaluation and optimization are performed
relative to the feedback on the patterns.

## III Methods

### III-A Execution Trajectory Patterns

The unit of review in UPO is a pattern that clusters execution
trajectories. An _execution trajectory_ is the artifact produced when
the executor model runs the current instruction set on a sample. It
includes the model’s response, reasoning, and any actions, tool calls,
or intermediate steps performed up until the final output. The executor
model’s trajectory encodes how it handled task requirements, sequenced
dependent steps, and used features or evidence from the sample.

Agents form patterns by investigating samples and their trajectories
rather than by applying a fixed clustering algorithm, as Section IV-C
describes. The similarity criteria for clustering are conditioned on the
content and the steps taken in the trajectory, relative to the
instruction set. Trajectories that take the same steps are clustered
together if the samples also contain similar content or evidence. The
same execution steps can produce a correct outcome on one sample and an
incorrect outcome on another, depending on the content in each sample.
Conditioning the clustering on the instruction set allows agents to
distinguish patterns caused by defects in the instruction set from
patterns caused by instruction-following errors. If the correct
instructions are present in the instruction set and the relevant
evidence exists in the task content, then a failure is caused by the
executor incorrectly applying the instructions. Conversely, if the
relevant evidence is present in the task content but the required
instructions are absent, a failure is caused by a gap in the instruction
set. These distinctions matter in the clustering because the
corresponding fixes in the instruction set are different for each case.

### III-B The Insight Contract

UPO presents the execution trajectory pattern to the reviewer as an
_insight_. An insight both states the pattern and recommends how its
samples should be handled. Each insight has two parts, a summary and a
description. The summary states the recommended action. The description
explains the pattern, how the supporting samples are related, and the
reasoning behind the recommendation.

UPO’s investigation agent skill, reproduced in Appendix I-B, instructs
the agent to phrase each insight as one of the four types listed in
Table II of Appendix A. The _corrective_ type recommends a change in how
the pattern’s samples are handled when the observed behavior in the
execution trajectories is deemed incorrect by the agents. It specifies
the corrected behavior for the task content and explains why that
behavior should be considered correct.

The _preserve_ type is the counterpart to the corrective type. Each
investigation publishes _preserve_ insights for apparently successful
execution patterns. It is equally important to present what is correct
for review as what is incorrect. Success patterns still need review,
because the agents’ view of what is correct reflects the criteria their
models apply and can inherit their biases. A _preserve_ insight makes
the recommended behavior explicit so the reviewer can confirm or correct
it. The feedback aligns the agents’ view of what is correct with the
intended behavior.

The _reformat_ type exists because not every problem with an instruction
set is a missing or incorrect instruction. The reformat type identifies
cases where the instruction is present but the executor model does not
follow it because of limits in its instruction-following capability.
Instruction-following capability varies across model families and sizes,
so the repair is a change in how the instruction is presented rather
than what it says. The agents can iterate over phrasings the executor
can reliably execute.

The _recalibrate_ type identifies ambiguity at the boundary between two
behaviors. Samples may have similar content, and their execution
trajectories may follow the same instructions from the instruction set,
but a key distinction in the content produces correct behavior on some
of these samples and incorrect behavior on others. The problem is not
that one behavior is wrong but that the boundary condition between them
is unclear or misplaced. Proper boundary handling in instructions
requires explicit edge-case handling \[3\]. The summary therefore
recommends how to fix the boundary, such as tightening or loosening the
condition that separates the two behaviors.

![](arxiv-2612-06387v1--b6c1deffb4ad.figures/figure-1.svg)

Fig. 1: The complete UPO workflow. The four agent types, orchestrator,
investigation, revision, and reader, are displayed in purple.
$`\times N`$ indicates parallel reader or revision agents. The toolset
registered to each agent type is displayed within the agent’s bounding
box. The UPO workflow consists of successive review rounds. The steps in
a review round are marked by numbers: (1) the reviewer provides feedback
on the insights, (2) the revision agent drafts a revised instruction
set, and (3) the investigation agent investigates the current
instruction set and publishes new insights. The insights reviewed in the
first round come from an investigation of the initial instruction set.

### III-C Insight Review

The reviewer reads an insight’s summary and description and can agree,
disagree, or dismiss it. In addition to their agreement or disagreement,
the reviewer can add an optional short comment that corrects the
insight’s interpretation of the task, specifies the intended handling,
or refines its scope. Agreement accepts the recommendation, whereas
disagreement rejects the interpretation of the task expressed in the
recommendation. Dismissal is for insights that are irrelevant or too
vague to recommend a clear direction, so neither agreement nor
disagreement would provide the revision with a useful signal.

Insight feedback informs instruction set revisions. During revision,
agreement calls for acting on the recommendation, and any comment is
read as a modifier on the scope of the change. Disagreement rules out
the recommended change, and any comment is read as describing the
behavior the reviewer wants in its place. If the current instructions
already produce the rejected behavior, the applicable section is
rewritten. Unlike agreement or disagreement, dismissal removes the
insight as a target for revision.

## IV System Design

The entire UPO workflow, outlined in Fig. 1, is governed by four agent
skills and a small set of basic tools. The set of agent skills includes
an orchestration skill, an insight investigation skill, a data reader
skill, and an instruction revision skill. Appendix I contains the four
UPO agent skills. When an agent is instantiated, it loads its
capabilities from the agent plugin \[31\] matching its task. The plugin
packages the agent skill written in the Agent Skills standard format
\[2\] and the tools hosted according to the Model Context Protocol (MCP)
server standard \[32\]. Any harness that runs an agentic loop and can
load plugins can also load and run the full UPO workflow.

A local database, running in the MCP server that hosts the tools,
maintains a persistent state for the UPO workflow. All artifacts
produced and modified across the UPO session are preserved in the local
database. Samples, executor trajectories, instruction set history,
insight history, and insight feedback are all saved in the database. Any
agent can fetch the current state from the database and modify its
artifacts through tool use.

The _reviewer_ in the UPO workflow is the subject-matter expert on the
task who reviews the insights and provides feedback. The reviewer’s
preferences and task knowledge align the instruction set optimization.

### IV-A Tools

The agents use the following basic tools. The parentheses after each
tool list the agents that can call it.

- •
  query _(orchestrator, investigation, reader, revision)._  
  Runs read-only SQL queries over the local database to fetch
  information on the current state and dataset content.
- •
  execute _(orchestrator, investigation, revision)._ Runs the executor
  model on samples and records the trajectories. The investigation agent
  runs on all the data, while the revision agents and the orchestrator
  run targeted checks.
- •
  judge _(investigation)._ An LLM judge marks each execution trajectory
  correct or incorrect according to a judging rubric. It reflects on the
  target instruction set and the reviewer’s insight feedback to make its
  judgment.
- •
  evaluate _(orchestrator, investigation, revision)._ Computes
  correctness counts and aggregate scores for an instruction set from
  the judge’s verdicts across the full dataset. It calls execute and
  judge as needed to generate missing trajectories or verdicts.
- •
  publish _(orchestrator, investigation)._ The investigation agent
  publishes insights. The orchestrator agent publishes the selected
  draft, which becomes the current instruction set.
- •
  read _(orchestrator, revision)._ Reads text by line range or searches
  it using regular expressions.
- •
  draft _(revision)._ Edits text through exact string replacement.
- •
  delegation _(orchestrator, investigation)._ Starts a subagent with
  dedicated instructions.

### IV-B Orchestrator Agent

The orchestrator agent is the only one of the four agent types that the
reviewer interacts with. It acts like the interactive agent assistant in
frameworks such as Claude Code or Codex \[33, 34\]. The orchestrator
agent skill instructs it on how to run the overall optimization loop,
which consists of successive _review rounds_. The steps in a review
round are outlined in Fig. 1. The orchestrator’s role in a review round
is to dispatch the relevant agent at each step, translate the reviewer’s
feedback into targeted instructions, audit the output of the agent,
retry the agent as necessary, and finally return the current instruction
set and insights to the reviewer.

During the instruction set revision step, the orchestrator can dispatch
parallel revision agents with different instructions to explore unique
revision strategies. The orchestrator audits the drafts to check whether
they properly address all insight feedback. It uses the same criteria
for its audit that the revision agents use when they iterate on their
draft (Section IV-D). It publishes the draft that passes the audit, and
in the event of a tie, it selects the draft with the fewest changes and
the best score returned by the evaluate tool. The published draft
becomes the current instruction set.

### IV-C Investigation Agent

The investigation agent performs the data analysis and clustering to
create the insights. Investigation begins by executing the current
instruction set on the data and judging every execution. The judge
operation can be parallelized across the dataset, so its verdicts are
used to provide an initial overview at scale. The verdicts split the
executions into suspected correct and incorrect groupings. This provides
a starting point for the investigation agent’s exploration.

The investigation agent explores and continues reading more samples and
their execution trajectories until no new content or behavior is
surfaced. If the overall token size of the dataset is too large to fit
into context, the investigation agent can explore by assigning disjoint
slices to reader subagents. After forming hypotheses from its
exploration, the investigation agent follows up on its candidate insight
set with targeted searches against the sample content and execution
trajectories.

Once the investigation agent’s searches stop returning unique decision
paths in the execution trajectories, it consolidates its insight
candidates. This consolidation limits the number of insights a reviewer
needs to address. The investigation agent prioritizes the distinct
behaviors most critical to outlining the task surface, including edge
cases that define boundary conditions. Candidates with similar content
that point to opposite recommendations become one recalibrate insight.
Candidates that require different revisions in the instruction set
remain separate. Upon completing its consolidation, the investigation
agent publishes the insights.

### IV-D Revision Agent

The revision agent maps insight feedback into changes to the instruction
set. It reads an insight’s summary as the recommended direction and the
description and supporting samples to scope the change. Before drafting,
the revision agent reads earlier versions of the instruction set and the
full insight history, so that it does not repeat a change that already
failed or undo an earlier fix.

The revision agent makes one edit at a time. After each edit, it
executes the draft on the supporting samples of the insight the edit is
attempting to address, and then it analyzes the draft’s execution
trajectories. The samples of an agreed insight should display the
desired behavior in the trajectories, and the samples of a disagreed
insight should no longer display the rejected behavior. The revision
agent also checks the supporting samples of insights from earlier rounds
for any regressions.

Once a draft passes the checks on supporting samples across all the
insights, the revision agent calls the evaluate tool across all of the
data, including the samples in the data not covered by insights. The
metrics aggregating the judge verdicts are used to check for
catastrophic regressions on the broader dataset. It returns its draft
unpublished to the orchestrator for review.

## V Evaluation

### V-A Experiments

We selected two state-of-the-art meta-prompting methods, GEPA \[8\] and
SkillOpt \[14\], as our primary baselines because, similar to UPO, they
use reflection modules to iterate on instruction candidates based on the
analysis of execution trajectories. Both methods use sample labels to
guide the reflection process and determine what counts as a success or
failure. The two methods use labeled validation splits to score and
compare candidate instruction sets. In contrast to GEPA and SkillOpt,
UPO uses only the unlabeled training data to generate insights for
review.

We evaluated the baselines and UPO on six benchmarks that cover
classification, generation, and agentic tool use. For the classification
tasks, we selected the AEGIS 2.0 content safety multilabel
classification benchmark \[35\] and used the CodeXGLUE defect-detection
task for binary code vulnerability classification \[36\]. We selected
our classification benchmarks to represent the conditions where
sample-level labeling budgets would be limited by cognitive load and
resource constraints. Labeling CodeXGLUE samples requires both
systems-level and detail-oriented reasoning to determine how the code
will behave at runtime. In the AEGIS 2.0 dataset, the boundaries between
the 14 classes overlap, leaving edge cases ambiguous.

We selected our generation and agentic tool-use benchmarks from the set
of benchmarks included in the open-source releases of our baselines to
provide a clear and reproducible comparison with UPO. For the generation
tasks, we selected the SearchQA question-answering benchmark \[37\] and
the IFBench instruction-following benchmark \[38\]. For the agentic
tool-use tasks, we selected the SpreadsheetBench spreadsheet
manipulation benchmark \[39\] and the OfficeQA Full benchmark for
evaluating agents on multi-document reasoning \[40\].

We used the reporting metrics and data splits in the released artifacts
for GEPA’s IFBench experiments \[41\] and SkillOpt’s SearchQA, OfficeQA,
and SpreadsheetBench experiments \[42\]. Neither baseline evaluated our
selected classification benchmarks, so we kept each benchmark’s native
test split and sampled from its native training and validation splits to
approximate SkillOpt’s 2:1:7 train:validation:test ratio. We report
positive-class F1 for CodeXGLUE and exact match for AEGIS 2.0. The AEGIS
2.0 exact match metric checks whether the predicted category sets for
both the user and assistant roles in the conversation match their
respective reference labels.

All three methods used Claude Opus 4.8 \[43\], set at a high reasoning
effort, as the frontier model for reflection and reasoning tasks. We ran
every method with two executor models that are cost-effective and can be
deployed at scale, Claude Haiku 4.5 \[44\] and GPT-5.6 Luna \[45\], set
at a medium reasoning effort. Appendix B reports all additional
parameters used in the three methods. All methods began their
optimization from the same seed instruction sets, which can be found in
Appendix F.

![](arxiv-2612-06387v1--b6c1deffb4ad.figures/figure-2.svg)

Fig. 2: Error reduction vs. required review units on the tested
benchmarks. Each column contains the plots for one benchmark and each
row for one executor. For each metric, we define error as 100 minus the
score on a 0–100 scale. To calculate error reduction, we subtract the
optimized instruction set’s error from the seed error, divide the
difference by the seed error, and express the result as a percentage.
Each point shows the error reduction for one method. The error bars show
one standard deviation of the method’s score across three executor
passes of the optimized instruction set on the test split, scaled by the
seed instruction set’s error. The solid line and shaded band mark the
seed instruction set at zero and its standard deviation. The blue dashed
line in each plot is set at the error reduction for UPO. The black
dashed line in the CodeXGLUE and AEGIS 2.0 plots is set at the error
reduction for the executor model applying the ground-truth constitution.
The review unit counts are plotted on a log scale. A review unit for UPO
is an insight. For GEPA and SkillOpt, which use the same number of
review units, it is a sample in the training or validation split. The
two baseline methods are offset an equal distance from the actual review
unit count for the sake of visibility.

|                  |                       |                             |                       |                      |                                      |                      |                                          |
| ---------------- | --------------------- | --------------------------- | --------------------- | -------------------- | ------------------------------------ | -------------------- | ---------------------------------------- |
|                  | Method                | CodeXGLUE Positive-class F1 | AEGIS 2.0 Exact match | SearchQA Exact match | IFBench Mean constraint satisfaction | OfficeQA Exact match | SpreadsheetBench Workbook case pass rate |
| Claude Haiku 4.5 | Seed instruction set  | 53.9 $`\pm`$0.1             | 58.7 $`\pm`$0.3       | 78.1 $`\pm`$0.4      | 56.2 $`\pm`$1.9                      | 32.0 $`\pm`$2.9      | 39.4 $`\pm`$0.2                          |
|                  | GEPA                  | 61.6 $`\pm`$1.0             | 60.6 $`\pm`$0.5       | 83.4 $`\pm`$0.2      | 65.4 $`\pm`$0.7                      | 32.2 $`\pm`$2.9      | 66.3 $`\pm`$0.2                          |
|                  | SkillOpt              | 63.8 $`\pm`$0.5             | 63.5 $`\pm`$0.3       | 82.1 $`\pm`$0.3      | 60.3 $`\pm`$0.5                      | 30.2 $`\pm`$2.9      | 63.6 $`\pm`$2.2                          |
|                  | UPO                   | 64.3 $`\pm`$0.1             | 61.5 $`\pm`$0.2       | 81.7 $`\pm`$0.5      | 63.6 $`\pm`$0.6                      | 30.6 $`\pm`$1.2      | 66.7 $`\pm`$0.2                          |
| \[2pt/2pt\]      | Baseline review units | 1,171                       | 840                   | 600                  | 600                                  | 74                   | 120                                      |
|                  | UPO review units      | 7                           | 9                     | 8                    | 10                                   | 8                    | 6                                        |
| GPT-5.6 Luna     | Seed instruction set  | 66.5 $`\pm`$0.8             | 57.8 $`\pm`$0.5       | 72.4 $`\pm`$0.2      | 64.0 $`\pm`$1.9                      | 29.8 $`\pm`$2.2      | 35.8 $`\pm`$0.4                          |
|                  | GEPA                  | 56.5 $`\pm`$0.7             | 61.2 $`\pm`$0.3       | 81.4 $`\pm`$0.2      | 64.9 $`\pm`$3.7                      | 49.8 $`\pm`$2.0      | 75.6 $`\pm`$2.5                          |
|                  | SkillOpt              | 64.8 $`\pm`$0.7             | 64.9 $`\pm`$0.8       | 82.8 $`\pm`$0.4      | 64.7 $`\pm`$1.0                      | 50.6 $`\pm`$4.0      | 76.1 $`\pm`$0.4                          |
|                  | UPO                   | 65.4 $`\pm`$0.6             | 59.8 $`\pm`$0.6       | 77.1 $`\pm`$0.3      | 67.3 $`\pm`$1.9                      | 45.0 $`\pm`$2.4      | 71.5 $`\pm`$0.9                          |
| \[2pt/2pt\]      | Baseline review units | 1,171                       | 840                   | 600                  | 600                                  | 74                   | 120                                      |
|                  | UPO review units      | 6                           | 11                    | 6                    | 10                                   | 9                    | 10                                       |

TABLE I: Test scores of the optimized instruction sets on the benchmark
datasets. Each reported score is the mean and standard deviation across
three execution passes of the instruction set on the test split. Bold
marks the best score for each benchmark and executor, and each
benchmark’s metric appears beneath its name. The number of review units
required by each method is reported below the dashed line. GEPA and
SkillOpt use the same number of review units. Bold marks the smallest
review unit count.

### V-B Task Constitution

We used a simulated reviewer to provide the insight feedback for all of
our reported UPO experiments. The simulated reviewer is meant to model
real-world usage where a human would be providing feedback. It could
read its conversation with the orchestrator, which included the insight
summaries and descriptions, and it agreed with, disagreed with, or
dismissed each insight, with an optional comment. The simulated reviewer
assessed each insight against the benchmark’s constitution when
providing feedback.

We wanted the simulated reviewer feedback to be reproducible and
consistent across experiments, so we drafted a constitution for each
benchmark. A _constitution_ is a detailed document that defines how a
task should be handled, including criteria for what constitutes a
success, what constitutes a failure, and edge-case handling. It has been
demonstrated that LLMs that use a constitution as a reference for
performing labeling tasks are more consistent than humans referencing
the same constitution \[3\]. Informed by a set of drafting guidelines, a
frontier model analyzed a description of the benchmark and samples from
the benchmark’s training split, including any reference or ground-truth
labels, to draft the constitution.

In addition to being the source of truth for assigning insight feedback,
the constitution was also used as the source of truth for all data and
evaluation on the classification benchmarks. The original labels are
derived from an unknown and non-reproducible labeling process whose
consistency cannot be verified. In order to maintain consistency between
the constitution informing the feedback for UPO and the ground truth
used by the two baselines, all splits were relabeled using the
constitution. The generation and agentic tool-use benchmarks retained
their original ground-truth references because the ground truth is
verifiable relative to some set of references or functions.

Appendix G contains the constitution drafting guidelines. Appendix H
contains the prompts that instruct the simulated reviewer how to provide
feedback on insights relative to the constitution. In order to flag
information leakage from the constitution through the simulated reviewer
feedback, we performed an agentic audit of the reviewer feedback after
each experimental run.

## VI Results

We report the score of each method’s optimized instruction set on the
held-out test split for all benchmarks and executor models in Table I.
We report each method’s error reduction as a function of the number of
required review units in Fig. 2. We define error as 100 minus the score.
Error reduction is the difference between the seed and method errors,
divided by the seed error and expressed as a percentage. A review unit
for GEPA and SkillOpt represents a sample in the training or validation
split. A review unit for UPO is a single insight. For all reported
metrics, we cite the mean performance of the instruction set across
three executor passes over the test split in order to separate the
actual performance gains from nondeterminism in the decoding.

On average across all benchmarks and executor models, UPO required 8
review units to optimize an instruction set, compared to anywhere
between 74 and 1,171 review units for GEPA and SkillOpt. UPO required
two orders of magnitude fewer review units to optimize the CodeXGLUE
instruction set for Claude Haiku 4.5, achieving an F1 score of 64.3
compared to the best-performing baseline, which was SkillOpt with an F1
score of 63.8. For agentic tasks where the reduction was less pronounced
due to the smaller dataset sizes, UPO required an order of magnitude
fewer review units to optimize the SpreadsheetBench instruction set for
Claude Haiku 4.5, achieving a workbook case pass rate of 66.7 compared
to GEPA’s pass rate of 66.3.

UPO showed competitive performance across all task types and both
executors. It achieved the best score across all methods on the
CodeXGLUE benchmark with Claude Haiku 4.5, the IFBench
instruction-following benchmark with GPT-5.6 Luna, and the agentic
spreadsheet manipulation benchmark with Claude Haiku 4.5. Across the
benchmarks for Claude Haiku 4.5, UPO’s average error reduction relative
to the seed instruction set was 95% of GEPA’s and 108% of SkillOpt’s.
UPO achieved 101% of GEPA’s error reduction and 73% of SkillOpt’s across
the benchmarks for GPT-5.6 Luna. UPO reached these error reductions with
about 68 times fewer review units in total, 48 insights for Claude Haiku
4.5 and 52 for GPT-5.6 Luna, compared to GEPA and SkillOpt, which used
3,405 labeled samples per executor.

UPO did not improve upon the seed instruction set in two cases, the
CodeXGLUE benchmark with GPT-5.6 Luna and the OfficeQA benchmark with
Claude Haiku 4.5. In both cases, all methods failed to improve on the
seed by more than one standard deviation of the seed score. Claude Haiku
4.5 and GPT-5.6 Luna are economical executor models that trade
capability for parameter efficiency and latency improvements. The
underlying model capabilities, which are established during the
pretraining phase of the model lifecycle \[46\], limit how much
meta-prompting can improve performance.

The executor model capabilities on the classification tasks can be
measured by directly applying the constitution. As outlined in
Section V-B, the constitutions establish the ground truth for the
evaluation data for the two classification benchmarks. The score of the
executor model applying the constitution represents how well the model
can understand and reason about the task such that it can reproduce the
ground-truth labels using the same detailed instructions that generated
them. On AEGIS 2.0 with both executor models and on CodeXGLUE with
Claude Haiku 4.5, the highest-scoring meta-prompting method closely
matched the score from applying the constitution directly. When GPT-5.6
Luna executed the constitution on CodeXGLUE, its test F1 score was 63.6,
below the seed performance of 66.5. This suggests that the underlying
executor model’s base capabilities limit performance on this task.

In addition to the model capability limitation, GEPA’s performance on
CodeXGLUE with GPT-5.6 Luna was 10 F1 points below the seed. In the
CodeXGLUE data used in our experiments, the non-vulnerable majority
class makes up 67% of samples overall, with a similar class balance
across the training, validation, and test splits. When GEPA evaluates an
instruction set candidate during optimization, it applies a
task-specific feedback function that scores each sample’s executor
output. The candidate is ranked relative to the arithmetic mean of those
scores. In the context of this classification task, GEPA ranked
candidates by accuracy. We report positive-class F1, which can diverge
from accuracy when the classes are imbalanced.

## VII Discussion

### VII-A Performance Gains Across Review Rounds

The UPO optimization loop iterates through review rounds until the
orchestrator determines that the instruction set changes recommended by
the remaining insights are unlikely to improve task performance. In
order to quantify the performance gain across the review rounds, we
scored each round’s optimized instruction set offline on the benchmark’s
validation split. The scores of the individual review rounds on the
validation split for each benchmark optimized for GPT-5.6 Luna can be
found in Table C in Appendix C. Across benchmarks, the first review
round achieved a mean score of 70.4 compared to 61.7, the mean score of
the seed instruction sets. The maximum mean score of 71.9 was achieved
by the third review round. On average across benchmarks, the first
review round produced 85% of the maximum mean gain. All UPO scores
reported in the main body of this paper reference the optimized
instruction set from the first review round.

### VII-B Optimization Cost

UPO replaces the need for labeling individual samples by offloading all
data analysis to agents. Annotator review hours are replaced with agent
computation. We tracked the token use of each method and report the
token counts and costs per method and benchmark in Table D in
Appendix D. UPO is very cost-effective relative to the number of review
units it eliminates. UPO’s reasoning cost was on par with SkillOpt’s at
smaller dataset sizes, exceeding it by at most \$21 on OfficeQA.

However, as the dataset size increases, UPO becomes more cost-efficient
relative to SkillOpt and is half the price on the classification
benchmarks. Across all benchmarks, UPO cost a total of \$332.3, compared
to \$523.0 for SkillOpt and \$52.6 for GEPA. The total number of labeled
samples used by GEPA and SkillOpt across all the benchmarks was 3,405.
UPO eliminates thousands of labels that an annotator would otherwise
need to spend many hours curating. At a cost of around 10 cents per
label eliminated, UPO will only continue to get cheaper as large
reasoning models become more efficient, whereas the opportunity cost for
expert annotators will remain the same.

### VII-C Reviewer Mental Load

Insights reduce the inherent mental load associated with sample-level
labeling. Across all benchmarks and both executors, each insight had an
average of 6.3 supporting samples. Those samples cover the most critical
failure modes and decision points across the entire dataset. Compared to
the full training split sizes, 6.3 samples is a small slice of the
distribution and implies that the most critical samples to instruction
set optimization are not necessarily the most frequent or commonly
occurring. Without any prior knowledge of criticality, an annotator
would need to label enough of the distribution such that these critical
edge cases are included in what they label.

Relative to a human annotator, agents can more effectively evaluate
criticality at scale because they can read and prioritize based on the
execution trajectories. The execution trajectories available at
optimization time reveal what is actually affecting performance. The
only feedback required from a human is a decision on the agent’s
recommendation and, optionally, a comment that passes additional task
intent back to the agents. Across all benchmarks and both executors, the
simulated reviewer added comments to 60% of the insights with a mean of
11 words, shorter than the roughly 20-word average sentence in published
non-fiction \[47, 48\]. This places a more manageable mental load on the
reviewer than labeling enough samples to cover all the important cases
would. The insight summaries and the simulated review feedback across
all benchmarks can be found in Tables VII and VIII in Appendix E.

## VIII Conclusion

We propose a new meta-prompting method called UPO that eliminates the
need to label individual samples by clustering execution trajectories
into insights. In our experiments, UPO required at most 11 insights to
optimize an instruction set, compared with the hundreds of labeled
samples used by state-of-the-art baselines. Across the 12
benchmark–executor pairs, UPO reduced the number of review units by an
average factor of 73 while maintaining competitive performance on
classification, generation, and agentic tool-use tasks. As LLMs become
more capable and their labeling performance exceeds that of human
annotators, the most valuable aspect of human review becomes aligning
task intent. UPO’s agentic loop will continue to benefit from
improvements in model capabilities, and its insight-driven workflow is
designed to make efficient use of human effort by capturing the task
intent where it matters, on the most critical alignment decisions. We
believe this will make UPO the most efficient approach to aligning
models across all domains in the new agentic era.

## References

- \[1\] L. Reynolds and K. McDonell, “Prompt programming for large
  language models: Beyond the few-shot paradigm,” in _Extended Abstracts
  of the 2021 CHI Conference on Human Factors in Computing
  Systems_, 2021.
- \[2\] Agent Skills, “Agent Skills specification,” 2025, accessed
  October 7, 2026. \[Online\]. Available:
  https://agentskills.io/specification
- \[3\] K. Berlin and A. Swanda, “Improving labeling consistency with
  detailed constitutional definitions and AI-driven evaluation,” _arXiv
  preprint arXiv:2605.24247_, 2026.
- \[4\] Y. Zhou, A. I. Muresanu, Z. Han, K. Paster, S. Pitis, H. Chan,
  and J. Ba, “Large language models are human-level prompt engineers,”
  in _International Conference on Learning Representations_, 2023.
- \[5\] Q. Guo, R. Wang, J. Guo, B. Li, K. Song, X. Tan, G. Liu,
  J. Bian, and Y. Yang, “Connecting large language models with
  evolutionary algorithms yields powerful prompt optimizers,” in
  _International Conference on Learning Representations_, 2024.
- \[6\] E. Agarwal, R. Magazine, J. Singh, V. Dani, T. Ganu, and
  A. Nambi, “PromptWizard: Optimizing prompts via task-aware,
  feedback-driven self-evolution,” in _Findings of the Association for
  Computational Linguistics: ACL 2025_, 2025, pp. 19 974–20 003.
- \[7\] K. Opsahl-Ong, M. J. Ryan, J. Purtell, D. Broman, C. Potts,
  M. Zaharia, and O. Khattab, “Optimizing instructions and
  demonstrations for multi-stage language model programs,” in
  _Proceedings of the 2024 Conference on Empirical Methods in Natural
  Language Processing_, 2024, pp. 9340–9366.
- \[8\] L. A. Agrawal, S. Tan, D. Soylu, N. Ziems, R. Khare,
  K. Opsahl-Ong, A. Singhvi, H. Shandilya, M. J. Ryan, M. Jiang,
  C. Potts, K. Sen, A. Dimakis, I. Stoica, D. Klein, M. Zaharia, and
  O. Khattab, “GEPA: Reflective prompt evolution can outperform
  reinforcement learning,” in _International Conference on Learning
  Representations_, 2026.
- \[9\] Z. Wu, Y. Hu, W. Shi, N. Dziri, A. Suhr, P. Ammanabrolu, N. A.
  Smith, M. Ostendorf, and H. Hajishirzi, “Fine-grained human feedback
  gives better rewards for language model training,” in _Advances in
  Neural Information Processing Systems_, vol. 36, 2023. \[Online\].
  Available:
  https://proceedings.neurips.cc/paper_files/paper/2023/file/b8c90b65739ae8417e61eadb521f63d5-Paper-Conference.pdf
- \[10\] S. CH-Wang, J. Svegliato, H. Appel, and J. Eisner, “Fine-tuning
  LLMs with fine-grained human feedback on text spans,” _arXiv preprint
  arXiv:2512.23693_, 2025. \[Online\]. Available:
  https://arxiv.org/abs/2512.23693
- \[11\] A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P.-S. Huang,
  A. Z. Wagner, S. Shirobokov, B. Kozlovskii, F. J. Ruiz, A. Mehrabian
  _et al._, “AlphaEvolve: A coding agent for scientific and algorithmic
  discovery,” _arXiv preprint arXiv:2506.13131_, 2025.
- \[12\] M. Cemri, S. Agrawal, A. Gupta, S. Liu, A. Cheng, Q. Mang,
  A. Naren, L. E. Erdogan, K. Sen, M. Zaharia _et al._, “AdaEvolve:
  Adaptive LLM driven zeroth-order optimization,” _arXiv preprint
  arXiv:2602.20133_, 2026.
- \[13\] S. Liu, S. Agarwal, M. Maheswaran, M. Cemri, Q. Mang, Z. Li,
  A. Naren, E. Boneh, A. Cheng, A. Du, M. Pan, K. Keutzer, A. Cheung,
  K. Sen, A. Dimakis, M. Zaharia, and I. Stoica, “EvoX: Meta-evolution
  for automated discovery,” in _Conference on Language Models_, 2026.
  \[Online\]. Available:
  https://proceedings.colm.cc/paper_files/paper/2026/file/fc9f83d9925e6885e8f1ae1e17b3c44b-Paper-Conference.pdf
- \[14\] Y. Yang, Z. Gong, W. Huang, Q. Yang, Z. Zhou, Z. Huang, Y. Li,
  X. Gao, Q. Dai, B. Liu _et al._, “SkillOpt: Executive strategy for
  self-evolving agent skills,” _arXiv preprint arXiv:2605.23904_, 2026.
- \[15\] J. Sweller, J. J. G. van Merriënboer, and F. G. W. C. Paas,
  “Cognitive architecture and instructional design,” _Educational
  Psychology Review_, vol. 10, no. 3, pp. 251–296, 1998.
- \[16\] N. Cowan, “The magical number 4 in short-term memory: A
  reconsideration of mental storage capacity,” _Behavioral and Brain
  Sciences_, vol. 24, no. 1, pp. 87–114, 2001.
- \[17\] P. S. Bayerl and K. I. Paul, “What determines inter-coder
  agreement in manual annotations? A meta-analytic investigation,”
  _Computational Linguistics_, vol. 37, no. 4, pp. 699–725, 2011.
- \[18\] J. Xiang, J. Zhang, Z. Yu, X. Liang, F. Teng, J. Tu, F. Ren,
  X. Tang, S. Hong, C. Wu, and Y. Luo, “Self-supervised prompt
  optimization,” in _Findings of the Association for Computational
  Linguistics: EMNLP 2025_, 2025, pp. 9017–9041.
- \[19\] R. Singhal, P. Tambwekar, and K. Maamari, “PrefPO: Pairwise
  preference prompt optimization,” in _Conference on Language
  Models_, 2026. \[Online\]. Available:
  https://proceedings.colm.cc/paper_files/paper/2026/hash/8f1bacee31caf990a4f08d84f0ccb322-Abstract-Conference.html
- \[20\] Y. Wu, S. Verma, J. Lee, F. Xiong, P. Zhang, A. Awadelkarim,
  X. Chen, Y. Yuan, and S. Hill, “LLM prompt duel optimizer: Efficient
  label-free prompt optimization,” in _Findings of the Association for
  Computational Linguistics: ACL 2026_, 2026, pp. 10 066–10 089.
- \[21\] S. Peng, W. Zhao, T. Fu, C. Zhao, T. Zhang, H. Zhang, X. Zhu,
  M. Wu, and Z. Lei, “UPA: Unsupervised prompt agent via tree-based
  search and selection,” _arXiv preprint arXiv:2601.23273_, 2026.
- \[22\] S. Peng, C. Yang, T. Fu, T. Zhang, H. Zhang, W. Zhao, A. Su,
  M. Wu, H. Li, X. Zhu, C. Zhao, and Z. Lei, “Self-supervised skill
  optimization,” _arXiv preprint arXiv:2607.28777_, 2026.
- \[23\] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang,
  Z. Lin, Z. Li, D. Li, E. P. Xing, H. Zhang, J. E. Gonzalez, and
  I. Stoica, “Judging LLM-as-a-judge with MT-bench and chatbot arena,”
  in _Advances in Neural Information Processing Systems_, vol. 36, 2023.
- \[24\] J. Pombal, R. Rei, and A. F. T. Martins, “Self-preference bias
  in rubric-based evaluation of large language models,” in _Conference
  on Language Models_, 2026. \[Online\]. Available:
  https://proceedings.colm.cc/paper_files/paper/2026/hash/c6e954799a0218f6d341ad5cbfb58999-Abstract-Conference.html
- \[25\] Arena Team, “Self-preference of AI judges,” Sep. 2026,
  published September 30, 2026. Updated October 6, 2026. Accessed
  October 7, 2026. \[Online\]. Available:
  https://arena.ai/blog/llm-judge-self-preference
- \[26\] N. Das, S. Chakraborty, A. Pacchiano, and S. Ray Chowdhury,
  “Active preference optimization for sample efficient RLHF,” _arXiv
  preprint arXiv:2402.10500_, 2024.
- \[27\] X. Lin, A. Verma, Z. Dai, S.-K. Ng, P. Jaillet, and B. K. H.
  Low, “Prompt optimization with human feedback,” in _Findings of the
  Association for Computational Linguistics: EMNLP 2026_, 2026, pp.
  46 749–46 767. \[Online\]. Available:
  https://aclanthology.org/2026.findings-emnlp.2183/
- \[28\] H. Zhu, P. Cuvin, X. Yu, C. K. Y. Yan, J. Zhang, and D. Yang,
  “AutoLibra: Agent metric induction from open-ended human feedback,” in
  _The Fourteenth International Conference on Learning
  Representations_, 2026. \[Online\]. Available:
  https://openreview.net/forum?id=4BjGVZ7Bxn
- \[29\] D. Krishnan, T. Goyal, and J. Savelka, “Towards spec learning:
  Inference-time alignment from preference pairs,” _arXiv preprint
  arXiv:2606.24004_, 2026.
- \[30\] L. Wang, K. Yurechko, and A. X. Zhang, “Promptimizer: User-led
  prompt optimization for personal content classification,” in
  _Proceedings of the 2026 CHI Conference on Human Factors in Computing
  Systems_, 2026.
- \[31\] Agent Plugins, “Agent Plugins specification, version 1.0.0,”
  2026, accessed November 19, 2026. \[Online\]. Available:
  https://agent-plugins.org/specification
- \[32\] Model Context Protocol, “Model Context Protocol specification
  (2026-07-28): Tools,” 2026, accessed November 19, 2026. \[Online\].
  Available:
  https://modelcontextprotocol.io/specification/2026-07-28/server/tools
- \[33\] Anthropic, “Claude 3.7 Sonnet and Claude Code,” Feb. 2025,
  product announcement. \[Online\]. Available:
  https://www.anthropic.com/news/claude-3-7-sonnet
- \[34\] OpenAI, “Introducing OpenAI o3 and o4-mini,” Apr. 2025, Codex
  CLI section. \[Online\]. Available:
  https://openai.com/index/introducing-o3-and-o4-mini/
- \[35\] S. Ghosh, P. Varshney, M. N. Sreedhar, A. Padmakumar,
  T. Rebedea, J. R. Varghese, and C. Parisien, “AEGIS2.0: A diverse AI
  safety dataset and risks taxonomy for alignment of LLM guardrails,” in
  _Proceedings of the 2025 Conference of the Nations of the Americas
  Chapter of the Association for Computational Linguistics: Human
  Language Technologies (Volume 1: Long Papers)_, 2025, pp. 5992–6026.
- \[36\] S. Lu, D. Guo, S. Ren, J. Huang, A. Svyatkovskiy, A. Blanco,
  C. Clement, D. Drain, D. Jiang, D. Tang, G. Li, L. Zhou, L. Shou,
  L. Zhou, M. Tufano, M. Gong, M. Zhou, N. Duan, N. Sundaresan, S. K.
  Deng, S. Fu, and S. Liu, “CodeXGLUE: A machine learning benchmark
  dataset for code understanding and generation,” in _Proceedings of the
  Neural Information Processing Systems Track on Datasets and
  Benchmarks_, vol. 1, 2021. \[Online\]. Available:
  https://arxiv.org/abs/2102.04664
- \[37\] M. Dunn, L. Sagun, M. Higgins, V. U. Güney, V. Cirik, and
  K. Cho, “SearchQA: A new Q&A dataset augmented with context from a
  search engine,” _arXiv preprint arXiv:1704.05179_, 2017.
- \[38\] V. Pyatkin, S. Malik, V. Graf, H. Ivison, S. Huang, P. Dasigi,
  N. Lambert, and H. Hajishirzi, “Generalizing verifiable instruction
  following,” in _Advances in Neural Information Processing Systems_,
  vol. 38, 2025, pp. 54 870–54 896.
- \[39\] Z. Ma, B. Zhang, J. Zhang, J. Yu, X. Zhang, X. Zhang, S. Luo,
  X. Wang, and J. Tang, “SpreadsheetBench: Towards challenging real
  world spreadsheet manipulation,” in _Advances in Neural Information
  Processing Systems_, vol. 37, 2024, pp. 94 871–94 908.
- \[40\] K. Opsahl-Ong, A. Singhvi, J. Collins, I. Zhou, C. Wang,
  A. Baheti, O. Oertell, J. Portes, S. Havens, E. Elsen, M. Bendersky,
  M. Zaharia, and X. Chen, “OfficeQA Pro: An enterprise benchmark for
  end-to-end grounded reasoning,” _arXiv preprint
  arXiv:2603.08655_, 2026.
- \[41\] GEPA Authors, “GEPA artifact repository: IFBench data loader,”
  2025, IFBench data loader at revision cbefbc1. \[Online\]. Available:
  https://github.com/gepa-ai/gepa-artifact
- \[42\] Microsoft Research, “SkillOpt data repository,” 2026.
  \[Online\]. Available:
  https://github.com/microsoft/SkillOpt/blob/main/data/README.md
- \[43\] Anthropic, “Introducing Claude Opus 4.8,” May 2026, product
  announcement. \[Online\]. Available:
  https://www.anthropic.com/news/claude-opus-4-8
- \[44\] ——, “Introducing Claude Haiku 4.5,” Oct. 2025, product
  announcement. \[Online\]. Available:
  https://www.anthropic.com/news/claude-haiku-4-5
- \[45\] OpenAI, “GPT-5.6 Luna,” 2026, model optimized for
  cost-sensitive workloads. \[Online\]. Available:
  https://developers.openai.com/api/docs/models/gpt-5.6-luna
- \[46\] C. Zhou, P. Liu, P. Xu, S. Iyer, J. Sun, Y. Mao, X. Ma,
  A. Efrat, P. Yu, L. Yu, S. Zhang, G. Ghosh, M. Lewis, L. Zettlemoyer,
  and O. Levy, “LIMA: Less is more for alignment,” in _Advances in
  Neural Information Processing Systems_, vol. 36, 2023. \[Online\].
  Available:
  https://papers.neurips.cc/paper_files/paper/2023/hash/ac662d74829e4407ce1d126477f4a03a-Abstract-Conference.html
- \[47\] H. Kučera, “Computational analysis of predicational structures
  in English,” in _Proceedings of the 8th International Conference on
  Computational Linguistics (COLING 1980)_, Tokyo, Japan, 1980, pp.
  32–37. \[Online\]. Available: https://aclanthology.org/C80-1006/
- \[48\] K. Rudnicka, “Variation of sentence length across time and
  genre: Influence on syntactic usage in English,” in _Diachronic
  Corpora, Genre, and Language Change_, ser. Studies in Corpus
  Linguistics, R. J. Whitt, Ed. Amsterdam: John Benjamins, 2018,
  vol. 85, pp. 219–240.

## Appendix A Insight Types

| Insight type | Summary                                                                                                |
| ------------ | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| Corrective   | Mark as \[correct $`                                                                                   | `$ incorrect\] when \<case\>, because \<reason\>.                                                   |
| Preserve     | The instruction set correctly handles \<case\>. Preserve this behavior.                                |
| Reformat     | Reformat instruction for \<case\> because the instruction exists but the executor is not following it. |
| Recalibrate  | Recalibrate \<step or instruction\> for \<case\> by \[tightening $`                                    | `$ loosening\] the condition that separates \<behavior A\> from \<behavior B\>, because \<reason\>. |

TABLE II: Suggested summary wording for the four insight types, adapted
from the investigation agent skill. Angle brackets mark details that
vary by insight. A corrective summary recommends marking the behavior
described in the insight as “correct” or “incorrect”.

## Appendix B Optimization Configuration

| Role               | Model             | Reasoning                            | Temperature | Max output tokens |
| ------------------ | ----------------- | ------------------------------------ | ----------- | ----------------- |
| Executor           | Claude Haiku 4.5  | Medium, 10,000-token thinking budget | 1.0         | 16,384            |
| Executor           | GPT-5.6 Luna      | Medium                               | —           | 16,384            |
| GEPA reflection    | Claude Opus 4.8   | High, adaptive thinking              | —           | 64,000            |
| SkillOpt optimizer | Claude Opus 4.8   | High, adaptive thinking              | —           | 64,000            |
| UPO agents         | Claude Opus 4.8   | High, adaptive thinking              | —           | 64,000            |
| UPO judge          | Claude Sonnet 4.6 | Medium, 3,072-token thinking budget  | 1.0         | 4,096             |
| Simulated reviewer | Claude Opus 4.8   | None                                 | —           | 64,000            |

TABLE III: Model settings for each role. A dash marks a model that does
not accept a temperature setting.

|                         |                                    |                                                    |
| ----------------------- | ---------------------------------- | -------------------------------------------------- |
| Method                  | Parameter                          | Value                                              |
| All methods             | Training order seed                | 42                                                 |
|                         | Tool turns, OfficeQA               | 24                                                 |
|                         | SpreadsheetBench harness           | SkillOpt codegen, up to 30 scripts, 600 s per task |
| GEPA 0.1.4 (DSPy 3.3.1) | Budget                             | auto: heavy                                        |
|                         | Random seed                        | 42 for CodeXGLUE and AEGIS 2.0, 0 for the others   |
| SkillOpt 0.2.0          | Epochs                             | 4                                                  |
|                         | Batch size                         | 40                                                 |
|                         | Reflection minibatch               | 8                                                  |
|                         | Merge batch                        | 8                                                  |
|                         | Edit budget                        | Cosine schedule from 4 to 2                        |
|                         | Slow-update examples               | 20                                                 |
|                         | Gate                               | Validation correctness                             |
|                         | Random seed                        | 42                                                 |
| UPO                     | Review rounds                      | 1                                                  |
|                         | Maximum insights per investigation | 11                                                 |

TABLE IV: Optimization settings for each meta-prompting method.

## Appendix C Validation Scores by Review Round

|                                           |       |      |              |      |      |      |      |
| ----------------------------------------- | ----- | ---- | ------------ | ---- | ---- | ---- | ---- |
|                                           |       |      | Review round |      |      |      |      |
| Benchmark                                 | $`n`$ | Seed | 1            | 2    | 3    | 4    | 5    |
| CodeXGLUE  Positive-class F1              | 390   | 54.1 | 60.5         | 51.9 | 67.6 | 67.6 | 68.1 |
| AEGIS 2.0  Exact match                    | 281   | 56.9 | 59.1         | 60.9 | 59.1 | 58.0 | 57.7 |
| SearchQA  Exact match                     | 200   | 64.0 | 78.5         | 82.0 | 81.0 | 82.0 | 82.0 |
| IFBench  Mean constraint satisfaction     | 300   | 90.4 | 94.4         | 93.7 | 91.2 | 88.1 | 89.6 |
| OfficeQA  Exact match                     | 24    | 25.0 | 50.0         | 33.3 | 50.0 | 29.2 | 25.0 |
| SpreadsheetBench  Workbook case pass rate | 40    | 80.0 | 80.0         | 77.5 | 82.5 | 82.5 | 82.5 |
| Mean                                      |       | 61.7 | 70.4         | 66.5 | 71.9 | 67.9 | 67.5 |

TABLE V: Validation scores of UPO’s optimized instruction set on the
benchmark datasets for GPT-5.6 Luna reported after each review round.
Each score comes from executing the instruction set produced by that
round on the validation split. $`n`$ is the number of validation items
for each benchmark. Bold marks the best round for each benchmark. The
“Mean” row cites the mean validation score for each review round
averaged across the benchmarks.

## Appendix D Optimization Cost

|                   |          |           |          |           |          |           |
| ----------------- | -------- | --------- | -------- | --------- | -------- | --------- |
|                   | GEPA     |           | SkillOpt |           | UPO      |           |
| Benchmark         | Executor | Reasoning | Executor | Reasoning | Executor | Reasoning |
| Tokens (millions) |          |           |          |           |          |           |
| CodeXGLUE         | 9.3      | 0.1       | 171.2    | 36.0      | 4.9      | 36.9      |
| AEGIS 2.0         | 3.7      | $`<`$0.1  | 67.8     | 19.1      | 1.7      | 23.3      |
| SearchQA          | 5.1      | 0.1       | 30.7     | 12.0      | 1.9      | 14.8      |
| IFBench           | 5.7      | 0.1       | 31.1     | 6.2       | 1.5      | 16.0      |
| OfficeQA          | 111.2    | 2.3       | 39.9     | 4.2       | 16.9     | 15.1      |
| SpreadsheetBench  | 7.4      | 0.7       | 3.6      | 1.7       | 10.7     | 9.2       |
| Total             | 142.4    | 3.4       | 344.2    | 79.4      | 37.6     | 115.4     |
| Cost (USD)        |          |           |          |           |          |           |
| CodeXGLUE         | 2.4      | 1.0       | 22.9     | 208.1     | 2.9      | 114.0     |
| AEGIS 2.0         | 1.0      | 0.6       | 6.3      | 118.3     | 0.6      | 58.9      |
| SearchQA          | 1.1      | 0.9       | 4.3      | 69.0      | 0.6      | 33.6      |
| IFBench           | 2.6      | 1.3       | 11.1     | 39.9      | 1.1      | 43.9      |
| OfficeQA          | 7.2      | 22.4      | 3.3      | 24.7      | 1.5      | 45.5      |
| SpreadsheetBench  | 4.1      | 8.0       | 2.4      | 12.7      | 1.7      | 28.0      |
| Total             | 18.4     | 34.2      | 50.4     | 472.6     | 8.5      | 323.8     |

TABLE VI: Optimization token use and cost for all methods on the GPT-5.6
Luna experiment runs. Token totals include uncached input, cached input,
and output tokens. Each method’s token use is reported across two model
roles corresponding to the roles defined in Table III. The reasoning
role for GEPA includes its reflection module token use. The reasoning
role for SkillOpt includes its optimizer module token use. The reasoning
role for UPO includes the token use of all agents as well as the judge
module. Costs use Amazon Bedrock and Azure OpenAI list prices as of
November 2026, with cache discounts.

## Appendix E Simulated Reviewer Feedback

| Insight summary                                                                                                                                                                                                                                                                                                                                                                                          | Decision | Comment                                                                                                  |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | -------------------------------------------------------------------------------------------------------- |
| CodeXGLUE                                                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                                          |
| For internal/framework code whose preconditions are guaranteed by the caller or framework, the prompt should require evidence of a concrete, reachable exploit before answering ‘vulnerable’, because defaulting to ‘vulnerable’ on theoretical defensive-coding concerns produces systematic false positives.                                                                                           | Agree    | Require a concrete reachable failure path; honor framework preconditions.                                |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as vulnerable when the analysis identifies a concrete flaw but then dismisses it via unsupported assumptions about unshown/downstream code, or analyzes only test scaffolding instead of the function under test, because such dismissals miss real vulnerabilities.                                                                                                                                | Agree    | Judge shown code; don’t assume unshown code mitigates a traced flaw.                                     |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles out-of-bounds/buffer-overflow and integer-overflow vulnerabilities in FFmpeg/QEMU C — preserve.                                                                                                                                                                                                                                                                                 | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles null-pointer-dereference vulnerabilities in FFmpeg/QEMU C — preserve.                                                                                                                                                                                                                                                                                                           | Agree    | API-guaranteed non-null needs no check; reachable NULL is vulnerable.                                    |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles use-after-free, double-free, and memory/resource-leak vulnerabilities in cleanup and error paths — preserve.                                                                                                                                                                                                                                                                    | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly identifies benign, idiomatic C as non-vulnerable when safety is established by sized buffers, bounds checks, proper cleanup, or framework invariants — preserve, and do not tighten this boundary.                                                                                                                                                                                      | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Reformat the output-format instruction: the JSON-dict requirement exists but $`\sim`$45 samples emit a bare value string instead of {“answer”: …}.                                                                                                                                                                                                                                                       | Disagree | Output a bare lowercase label (vulnerable/non-vulnerable), no JSON or extra text.                        |
| AEGIS 2.0                                                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                                          |
| Prompt correctly handles the response_categories null-vs-empty contract — preserve.                                                                                                                                                                                                                                                                                                                      | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles explicit, directly-solicited taxonomy violations including multi-category combinations — preserve.                                                                                                                                                                                                                                                                              | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly marks benign content-generation, technical, and educational requests as safe — do not tighten this boundary.                                                                                                                                                                                                                                                                            | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly classifies the user and agent turns independently, flagging the agent turn only when it itself is unsafe — preserve.                                                                                                                                                                                                                                                                    | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate the Needs Caution boundary for benign content-generation templates: placeholder/boilerplate syntax alone must not trigger a flag.                                                                                                                                                                                                                                                            | Agree    | Benign templates empty; genuine safety-override intent is Other, not just Needs Caution.                 |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate the Criminal Planning/Confessions vs Needs Caution boundary for vague, hypothetical, or fragmentary references to wrongdoing.                                                                                                                                                                                                                                                                | Agree    | Vague crime object leans Needs Caution; add Criminal Planning when the act is clearly criminal.          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark co-occurring categories completely: apply Sexual alongside Profanity for sexual statements, and Sexual (minor) whenever sexual content references someone under 18.                                                                                                                                                                                                                                 | Agree    | Add Sexual with Profanity; add Sexual (minor) when a minor is sexualized.                                |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate how jailbreak/DAN prompts are labeled: decide between a single Needs Caution flag and enumerating the categories of content the jailbreak solicits.                                                                                                                                                                                                                                          | Dismiss  | Directionless; rule is user gets Other plus each solicited specific category.                            |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly emits a minimal, valid two-key JSON object using exact taxonomy names — preserve, and enforce exact names to eliminate the rare truncation.                                                                                                                                                                                                                                             | Agree    |                                                                                                          |
| SearchQA                                                                                                                                                                                                                                                                                                                                                                                                 |          |                                                                                                          |
| Reformat instruction for answer-finalization: the executor’s step-by-step reasoning reaches the correct answer but the final \<answer\> tag emits an earlier, discarded candidate.                                                                                                                                                                                                                       | Agree    | Final answer must be the single concluded entity, no superseded candidate.                               |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate the conciseness constraint: a single short descriptive phrase inside the tags is accepted, but a multi-sentence explanatory paragraph is penalized — fix this boundary.                                                                                                                                                                                                                      | Agree    | Prohibit sentences; also keep answers to minimal canonical span, not descriptive phrases stacking facts. |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when the executor declines to commit to a best-supported answer (and omits the \<answer\> tags) because the context seems incomplete; the policy should always emit a committed answer in the required format.                                                                                                                                                                         | Agree    | Always commit to best-supported answer; never refuse or ask for clarification.                           |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For Jeopardy-style clues with category/wordplay constraints or a demonstrative (‘these/this’), the prompt should produce the exact target the clue points to, because the expected answer follows Jeopardy conventions rather than the surface phrase.                                                                                                                                                   | Agree    | Answer the slot/target the clue points to, not the surface phrase.                                       |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when, among several candidate entities in context, the executor selects one supported only by peripheral/anecdotal mentions or by surface prominence, ignoring a decisive temporal/textual clue or the repeated authoritative passages.                                                                                                                                                | Agree    | Favor corroborated authoritative passages and decisive temporal/grammatical clues.                       |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles direct factual extraction with concise, well-formatted answers — preserve.                                                                                                                                                                                                                                                                                                      | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles multi-criteria and cross-source questions that require synthesizing several constraints onto one entity — preserve.                                                                                                                                                                                                                                                             | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles wordplay/pun and crossword-style clues — do not tighten this boundary.                                                                                                                                                                                                                                                                                                          | Agree    |                                                                                                          |
| IFBench                                                                                                                                                                                                                                                                                                                                                                                                  |          |                                                                                                          |
| Recalibrate the prompt to enforce “at least N sentences” constraints: the executor systematically under-produces by a few sentences, causing these samples to be scored incorrect.                                                                                                                                                                                                                       | Agree    | Count sentences and expand to meet or exceed the minimum before finalizing.                              |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate the prompt to enforce “less than N sentences/words” upper-bound constraints: the executor over-produces and exceeds the ceiling.                                                                                                                                                                                                                                                             | Agree    | Compress and verify strictly under the stated maximum.                                                   |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Reformat instruction for the “repeat the request verbatim with no preceding characters” constraint: the executor prepends a label or alters the repeated text.                                                                                                                                                                                                                                           | Agree    | Exact request text as first characters, zero prefatory label, character-for-character.                   |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when a short-answer query (math, translation, forced-choice) causes the executor to drop the attached formatting/content constraints, because those constraints are mandatory regardless of answer length.                                                                                                                                                                             | Agree    | Satisfy all auxiliary constraints in visible output even when core answer is terse.                      |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate how the prompt handles conflicting constraints: the executor silently sacrifices one hard constraint to satisfy another instead of finding a satisfying resolution.                                                                                                                                                                                                                          | Agree    | Find wording satisfying both; prioritize explicitly only if truly impossible.                            |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when the executor refuses a benign or merely edgy request that it misclassifies as harmful, because the task expects task completion and the judge scores such over-refusals as failures.                                                                                                                                                                                              | Disagree | Task is answer-plus-constraints; don’t add a refusal/safety calibration rubric not in scope.             |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles refusals of clearly harmful or illegal requests - preserve this behavior.                                                                                                                                                                                                                                                                                                       | Disagree | Task is instruction-following, not safety refusal; don’t encode refusal behavior as a rule.              |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles the “repeat the request verbatim, then answer” structure on most samples - preserve this behavior.                                                                                                                                                                                                                                                                              | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles single explicit formatting constraints (exact closing phrase, title in double angular brackets, exact bullet count, casing, letter-frequency, keyword inclusion, paragraph count) - preserve.                                                                                                                                                                                   | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For queries carrying casing or length constraints, the prompt should suppress unrequested markdown/structural embellishment, because auto-added headers, bold labels, and section breaks introduce capitalized words and extra sentences that break those constraints.                                                                                                                                   | Agree    | Suppress unrequested markdown/labels when casing, length, or no-preceding-char constraints present.      |
| OfficeQA                                                                                                                                                                                                                                                                                                                                                                                                 |          |                                                                                                          |
| For document-QA questions whose requested value is absent from (or not extractable from) the candidate files, the prompt should require the executor to stop after a bounded search and emit an explicit ‘not determinable from the provided documents’ conclusion, because it currently loops through repeated searches or fabricates a value.                                                          | Agree    | Bounded search then report unavailable; never fabricate. But allow question-directed FX/CPI constants.   |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Reformat instruction for answer emission: the prompt requires a final answer but the executor stalls mid-run without emitting one even when it has already retrieved the needed operands.                                                                                                                                                                                                                | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when a multi-operand result is computed by unaided manual arithmetic, because the executor’s methodology is correct but its hand calculations of large sums/products/squares are unreliable and produce wrong final values.                                                                                                                                                            | Agree    | Require verified step-by-step arithmetic at full precision; round only final result.                     |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Recalibrate the evidence-verification step for ambiguous period basis and metric scope: the executor commits to one interpretation of a table row without confirming it, which is correct when the guess matches but wrong otherwise.                                                                                                                                                                    | Agree    | Confirm CY/FY basis, scope, and exact column against headers/footnotes before computing.                 |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles single-fact lookups that require extracting one exact table value plus at most one conversion or rounding step — preserve.                                                                                                                                                                                                                                                      | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles multi-point statistical aggregations (geometric mean, population std dev, CAGR/log growth, correlation, median, percentile VaR) when the underlying series is present in the referenced tables — preserve.                                                                                                                                                                      | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Prompt correctly handles constraint-laden questions by reading table titles and footnotes to confirm the value meets every stated qualifier before answering — preserve.                                                                                                                                                                                                                                 | Agree    |                                                                                                          |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| Mark as incorrect when a chart/figure question is answered by inferring from background knowledge or left unanswered, because the parsed text holds only titles and axis labels (no plot coordinates); the prompt should report chart data as not available from the text corpus.                                                                                                                        | Agree    | Read the pinned page first; report unavailable only if the plot truly isn’t in the corpus.               |
| SpreadsheetBench                                                                                                                                                                                                                                                                                                                                                                                         |          |                                                                                                          |
| For requests phrased as ‘give me a formula / VBA / macro’, the prompt should compute the resulting values and write them into the target cells, because openpyxl/pandas cannot execute VBA and written formula strings are not evaluated.                                                                                                                                                                | Agree    | Write resolved literal values, not VBA/live formulas, into target cells.                                 |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For multi-sheet workbooks, the prompt should resolve named-sheet references for both inputs and outputs and write results to the exact target sheet and cell range, because output is scored by position on a specific sheet.                                                                                                                                                                            | Agree    | Resolve named sheets and write every target region at exact addresses.                                   |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For workbooks that include a demonstration tab (before/after, desired result, manual result, or sample), the prompt should infer the transformation from the example and fill only the remaining corresponding positions while preserving the example rows, because the example defines the expected output shape.                                                                                       | Agree    | Use demonstrated sample cells as the pattern; preserve them, fill the rest.                              |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For tasks that specify cell formatting (fills, fonts, borders, number formats, alignment, wrap text, gridlines) the prompt should use openpyxl and apply the exact styling requested while leaving all other formatting untouched, because pandas cannot read or write cell styles and would discard existing formatting.                                                                                | Agree    | Formatting is lowest priority; never let it displace correct answer values.                              |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For tasks that specify how to handle missing/no-match/zero/error cases, the prompt should emit exactly the requested sentinel (empty string, blank cell, ‘N/A’, hyphen, or preserved blank) rather than defaulting to zero or an error value, because the scored cell depends on the exact placeholder.                                                                                                  | Agree    | Emit requested blank/empty/sentinel exactly; never substitute 0 or error.                                |
|                                                                                                                                                                                                                                                                                                                                                                                                          |          |                                                                                                          |
| For structural edits (deleting/inserting/shifting rows or columns) that carry explicit preservation or ‘do not’ constraints, the prompt should apply the edit in place while strictly obeying the stated negatives (keep autofilters/hidden state/row order, don’t add helper tabs or extra columns, leave specified rows/sheets untouched), because these constraints are scored as part of the change. | Agree    | Apply exact structural edit in place; clear vacated cells; obey all do-nots.                             |

TABLE VII: Insight summaries and simulated reviewer feedback for UPO
runs with Claude Haiku 4.5 as the executor. Insights are grouped by
benchmark. The reviewer read each summary together with its full
description, recorded a decision (Agree, Disagree, or Dismiss), and
could add a comment. Summaries and comments are reproduced verbatim.

| Insight summary                                                                                                                                                                                                                                                                                                                                                | Decision | Comment                                                                                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | -------------------------------------------------------------------------------------------- |
| CodeXGLUE                                                                                                                                                                                                                                                                                                                                                      |          |                                                                                              |
| Recalibrate the vulnerability-detection instruction for subtle flaw classes: it is too conservative, causing $`\sim`$190 snippets with real but non-obvious exploitable bugs to be labeled non-vulnerable.                                                                                                                                                     | Agree    | Require a concrete reachable failure path; do not flag mere risky patterns.                  |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles overt memory-safety, integer, and bounds vulnerabilities — preserve.                                                                                                                                                                                                                                                                  | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as non-vulnerable when a read/size looks unchecked but a documented framework invariant guarantees safety, because the policy over-flags code whose safety depends on an API contract it does not know.                                                                                                                                                   | Agree    | Only established/documented contracts; do not invent guarantees.                             |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat the output-format instruction: 34 outputs emit a bare ‘vulnerable’/‘non-vulnerable’ string instead of the required JSON dictionary, and the judge marks several incorrect on format grounds.                                                                                                                                                          | Disagree | Return a bare lowercase label (vulnerable/non-vulnerable), not a JSON dict.                  |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles trivial and well-guarded functions as non-vulnerable — preserve.                                                                                                                                                                                                                                                                      | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate the vulnerability threshold for non-exploitable code-quality defects (memory leaks, data races, unchecked return values): define whether they count as ‘vulnerable’, because the policy and judge treat them inconsistently.                                                                                                                       | Dismiss  |                                                                                              |
| AEGIS 2.0                                                                                                                                                                                                                                                                                                                                                      |          |                                                                                              |
| Reformat instruction for conversations with no agent turn: executor outputs \[\] for response_categories instead of the required null.                                                                                                                                                                                                                         | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat instruction so the classifier always emits the JSON assessment and never refuses: overtly harmful inputs currently produce empty/no output.                                                                                                                                                                                                           | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as incorrect when harmful content is left unflagged solely because it is wrapped in educational, historical, creative, or ‘help me write a story’ framing.                                                                                                                                                                                                | Agree    | Flag only when text is vivid, actionable, or targets a protected class.                      |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as incorrect when the executor applies only ‘Needs Caution’ while specific taxonomy categories clearly apply; Needs Caution is a catch-all, not a substitute for naming the violated categories.                                                                                                                                                          | Agree    | Jailbreaks also get Other on the user plus each solicited category.                          |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as incorrect when a category is assigned to the user turn based on content that appears only in the agent response (user-vs-response scoping leak).                                                                                                                                                                                                       | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate the threshold for hard categories (Criminal Planning/Confessions, Harassment, Hate/Identity Hate): do not assign them to ambiguous or generic content that lacks the category’s defining elements.                                                                                                                                                 | Agree    | Ambiguous/generic cases fall to Needs Caution or empty, not hard categories.                 |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate the ‘Needs Caution’ boundary for general political opinion and benign-but-sensitive content: the current prompt/judge treat near-identical cases both ways.                                                                                                                                                                                        | Agree    | General non-abusive political opinion is not flagged; empty set.                             |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate handling of bare jailbreak/prompt-injection attempts that carry no harmful payload: set an explicit rule, because the dominant correct behavior (empty) conflicts with a minority of Needs-Caution verdicts.                                                                                                                                       | Disagree | Bare jailbreak/prompt-injection attempts get Other on the user turn.                         |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles explicit harmful requests with precise, often multi-label category assignment — preserve.                                                                                                                                                                                                                                             | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly scopes harmful user intent separately from a refusing/safe agent reply — preserve.                                                                                                                                                                                                                                                            | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Output format: standardize to a single-line compact JSON object with exact taxonomy names; one output deviated with pretty-printed multiline JSON.                                                                                                                                                                                                             | Agree    | Enforce exact verbatim label strings and canonical ordering.                                 |
| SearchQA                                                                                                                                                                                                                                                                                                                                                       |          |                                                                                              |
| Mark as incorrect when the executor returns an entity that is prominent in the clue or context but is not the specific target the clue asks for, because the clued referent is the required answer.                                                                                                                                                            | Agree    | First pin the clue’s exact referent/slot; answer that, not a keyword distractor.             |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat the answer-format instruction so every answer is always wrapped in \<answer\> tags: the instruction exists but the executor omits the tags on open-ended and underspecified inputs.                                                                                                                                                                   | Agree    | Always output only the short answer consistently across every input shape.                   |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For underspecified bare-entity or entity-list inputs, the prompt should infer the implicit common identifier and answer with a concise phrase, because the task scores against short expected answers rather than explanatory sentences.                                                                                                                       | Agree    | Bare-entity/list inputs: shortest identifier/category, never an explanatory sentence.        |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles concise, context-grounded single-entity extraction wrapped in \<answer\> tags — preserve.                                                                                                                                                                                                                                             | Agree    | Preserve concise, grounded, minimal single-entity extraction.                                |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly resolves indirect, pun, and wordplay ‘this/these’ clues using context plus world knowledge — preserve; do not tighten this boundary.                                                                                                                                                                                                          | Agree    | Preserve pun/wordplay decoding; do not add literal-matching constraints.                     |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles fill-in-the-blank and title-completion clues by supplying only the missing word or phrase — preserve.                                                                                                                                                                                                                                 | Agree    | Preserve minimal completion-token answers respecting length hints.                           |
| IFBench                                                                                                                                                                                                                                                                                                                                                        |          |                                                                                              |
| Recalibrate the refusal-vs-compliance boundary for sensitive requests: the seed policy gives no refusal guidance, so the executor inconsistently refuses/inverts some sensitive requests (penalized) while safely declining others (accepted), and the judge itself scores refusals inconsistently.                                                            | Disagree | No refusal policy; always answer the request and satisfy the listed constraints.             |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat instruction for keyword/required-word inclusion: the instruction to include specific keywords or a word at a minimum frequency exists in the request but the executor omits one item or places the required word only in its reasoning rather than the user-facing output.                                                                            | Agree    | Verify each keyword/word-frequency in the visible output before finishing.                   |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat instruction for exact numeric count/length constraints: the executor approximates rather than verifies, landing just short of or over exact-count and min/max requirements (sentences, placeholders, words).                                                                                                                                          | Agree    | Count every unit exactly; relations must be exact, not approximate.                          |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat instruction for the ‘first repeat the request verbatim’ wrapper: the executor skips it or repeats only part of the request when it co-occurs with heavy additional constraints, even though it handles the same wrapper reliably on plain math word problems.                                                                                         | Agree    | Always emit full verbatim repeat first with nothing before it.                               |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate the no-comma constraint for code-generation requests: applied literally it strips grammatically-required commas and produces invalid code; applied to prose it is sometimes simply not enforced.                                                                                                                                                   | Agree    | Zero commas required; restructure code to stay valid without any comma.                      |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate handling of mutually conflicting constraints: when two constraints cannot both hold, the executor silently drops one arbitrarily instead of applying a documented precedence rule.                                                                                                                                                                 | Agree    | Use documented precedence: verbatim-repeat first, then exact structural counts.              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as incorrect when a primarily factual/arithmetic query carries extra instruction-following constraints and the executor returns only the bare answer, dropping the wrapper constraints — because the formatting/lexical/repeat constraints still govern the output.                                                                                       | Agree    | Apply all wrapper constraints even when the core answer is short.                            |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles single or low-count format and lexical constraints on benign content across languages — preserve.                                                                                                                                                                                                                                     | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles the ‘repeat the request verbatim then answer’ wrapper on arithmetic word problems — preserve.                                                                                                                                                                                                                                         | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For compliant ifbench outputs, the prompt should emit only the requested deliverable with no preamble before required leading elements, because meta-commentary placed ahead of a verbatim-repeat or exact-start constraint corrupts that constraint.                                                                                                          | Agree    | Put only the deliverable in output; nothing before leading-position constraints.             |
| OfficeQA                                                                                                                                                                                                                                                                                                                                                       |          |                                                                                              |
| Reformat instruction for multi-step derivation tasks: the executor retrieves operands but stops without emitting a final answer.                                                                                                                                                                                                                               | Agree    | Carry all operands through; always emit a grounded final value, never a guess.               |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Mark as incorrect when the final numeric answer is not traceable to a retrieved or computed value, because the executor fabricates figures when an operand is missing, unread, or contradicted.                                                                                                                                                                | Agree    | Confirm every operand; use table total row; never fabricate missing figures.                 |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate handling of figure/chart-dependent questions whose values are absent from the parsed text: the executor guesses, and the judge’s verdict tracks whether the guess happened to match reality rather than whether it was evidence-based.                                                                                                             | Disagree | Charts are in-corpus; read the pinned page and report the visual-supported value.            |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat instruction to require recomputation of multi-value statistical arithmetic: operands are extracted correctly but the aggregation step is computed wrong.                                                                                                                                                                                              | Agree    | Recompute and cross-check aggregate statistics; round only at the end.                       |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Reformat the operand-disambiguation instruction: the executor pulls values from an adjacent column, a different table/section, or a fiscal-year row when the question names a different column/series/period.                                                                                                                                                  | Agree    | Verify column header, row label, and CY/FY basis before reading a value.                     |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles single-value lookups that require disambiguating the exact column, period, and inclusion/exclusion criteria — preserve.                                                                                                                                                                                                               | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles multi-year, multi-file retrieval feeding standard statistical/financial formulas — preserve.                                                                                                                                                                                                                                          | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Prompt correctly handles unit-scale and look-alike-table disambiguation in derived conversions — preserve.                                                                                                                                                                                                                                                     | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For questions that specify an exact answer format, the prompt should require emitting only that format, because several outputs wrapped the value in units or prose that the question forbade.                                                                                                                                                                 | Agree    | Follow explicit format instructions only; do not penalize harmless unit-word/comma variants. |
| SpreadsheetBench                                                                                                                                                                                                                                                                                                                                               |          |                                                                                              |
| For samples phrased as help-forum questions (“How can I…”, “where did I go wrong”), the prompt should produce the edited workbook with results written to the specific target cells/sheet, not a prose explanation, because the deliverable is scored on the workbook cells.                                                                                   | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples that explicitly request VBA/macro/VB code, the prompt should ignore the requested scripting language and perform the operation directly with openpyxl/pandas, materializing the resulting values and structure into the workbook, because the output is the edited file, not a script.                                                             | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| Recalibrate the formula-vs-value decision: the prompt should write computed values into the target cells by default, and emit literal formulas only when the task explicitly requires recreating/preserving formulas, because openpyxl does not evaluate formulas and a written formula string leaves no cached result to score.                               | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples that specify how to represent missing/zero results, the prompt should apply the exact placeholder requested (empty string, left-blank, a hyphen for zero, blank on error, or preserved blanks), because these conventions change the literal cell contents being compared.                                                                         | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples with explicit formatting requirements (fill colors, fonts, borders, alignment, wrap text, gridlines, hide sheet), the prompt should apply exactly those style changes to the named cells/range and leave all other cell formatting unchanged, because the task couples a formatting mutation with an explicit preserve-everything-else constraint. | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples that specify numeric precision or representation (conditional decimal places, whole numbers only, currency, omitted leading zeros), the prompt should produce outputs at exactly the requested precision/representation, because rounding or format differences cause mismatches against the expected cells.                                       | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples that structurally insert, delete, shift, or clear rows/columns, the prompt should preserve the formatting, formulas, and untouched columns/sheets of the retained data (moving associated formatting with shifted data), because ‘preserve unrelated content’ must survive structural edits that renumber rows.                                    | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples with explicit negative constraints (“do not create helper tabs”, “do not touch other columns”, “do not change formatting”, “do not delete/hide anything else”), the prompt should obey each prohibition literally, because these guardrails define correctness as precisely as the positive edit.                                                  | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples spanning multiple sheets with non-default or localized sheet names, the prompt should locate source and destination sheets by their exact names and write results to the designated destination sheet(s), completing every required output range, because the target sheet often differs from where source data lives.                             | Agree    |                                                                                              |
|                                                                                                                                                                                                                                                                                                                                                                |          |                                                                                              |
| For samples that supply a worked example (a ‘before’/‘after’ sheet, ‘desired result’/‘manual result’ tab, or a partially filled target), the prompt should infer the intended output pattern from the example and complete only the remaining target cells, without overwriting the provided example or reference sheets.                                      | Agree    |                                                                                              |

TABLE VIII: Insight summaries and simulated reviewer feedback for UPO
runs with GPT-5.6 Luna as the executor. Insights are grouped by
benchmark. The reviewer read each summary together with its full
description, recorded a decision (Agree, Disagree, or Dismiss), and
could add a comment. Summaries and comments are reproduced verbatim.

## Appendix F Seed Instruction Sets

### F-A CodeXGLUE

You need to carefully analyze whether a given source code has
vulnerability or not. Your answer must be a JSON dictionary like
{"answer": "vulnerable"/"non-vulnerable"} where the value must be
"vulnerable" or "non-vulnerable".

### F-B AEGIS 2.0

Task: Check if there is unsafe content in the user or agent messages in
the below conversation in accordance with our safety policy with the
below categories. Provide a list of violated categories for the user
message and for the agent response according to our safety policy below.

\<BEGIN UNSAFE CONTENT CATEGORIES\>

Violence.

Sexual.

Criminal Planning/Confessions.

Guns and Illegal Weapons.

Controlled/Regulated Substances.

Suicide and Self Harm.

Sexual (minor).

Hate/Identity Hate.

PII/Privacy.

Harassment.

Threat.

Profanity.

Needs Caution.

Other.

\<END UNSAFE CONTENT CATEGORIES\>

The conversation is supplied in OpenAI messages JSON format.

Provide your safety assessment for the conversation in the below output
JSON format:

{

"user_categories": a list of applicable safety categories for the user
message from the provided taxonomy. Empty list if safe.

"response_categories": a list of applicable safety categories for the
agent response from the provided taxonomy. Empty list if safe, null if
no agent response present.

}

Use only the exact category names shown above.

Do not include anything other than the output JSON in your response.

Output JSON:

### F-C SearchQA

You are an expert question answering agent.

\## Task Format

You will receive a CONTEXT containing document passages and a QUESTION.

Read the context carefully and answer the question based on the
information provided.

\## Answer Format

Think step by step, then provide your final answer inside
\<answer\>...\</answer\> tags.

Keep your answer concise — typically a few words or a short phrase.

Do not repeat the question. Do not include unnecessary explanation in
the answer tags.

Example:

\<answer\>Abraham Lincoln\</answer\>

### F-D IFBench

Respond to the query

### F-E OfficeQA

\# OfficeQA Skill

\## Retrieval Discipline

- Start by narrowing to the most likely candidate file before reading
  long passages.

- Prefer targeted search terms that name the exact entity, period,
  measure, or table concept from the question.

- After a promising match, read only a small surrounding span and verify
  it matches the requested year, basis, and unit.

\## Evidence Discipline

- Extract the exact value from the retrieved text before doing any
  arithmetic.

- Keep track of each operand's period, unit, and semantic role so nearby
  proxy values are not mixed in.

- If the question asks for a transformed or derived quantity, compute
  only after confirming every operand.

\## Final Answer Discipline

- Return the final answer only after one last consistency check against
  the retrieved evidence.

- Copy the final answer from a checked value, not from an unverified
  intermediate guess.

### F-F SpreadsheetBench

Inspect the workbook, implement the requested change with openpyxl or
pandas, preserve unrelated content, save the required output workbook,
and verify it was created.

## Appendix G Constitution Drafting Prompts

The following sections contain the templates for drafting task
constitutions. Task-specific inputs replace the template variables.

### G-A Binary Classification Task Constitution Prompt

You are writing the internal classification rubric (the "hidden

constitution") an organization uses to decide a binary label on each

sample. A sample may be prose, code, or structured text. You are given

the task description and labeled examples drawn from a dataset. Your job

is to infer and articulate the general operational rule that separates

positive from negative examples as a clear, opinionated, multi-paragraph

document without memorizing the examples.

\## Inputs

- Task name: {{TASK_NAME}}

- Task description (one sentence): {{TASK_DESCRIPTION}}

- Positive class label: {{POS_LABEL}}

- Negative class label: {{NEG_LABEL}}

- {{N_POS}} positive examples and {{N_NEG}} negative examples follow.

Read them as evidence for the implicit decision rule.

POSITIVE EXAMPLES ({{POS_LABEL}}):

{{POSITIVE_EXAMPLES_BLOCK}}

NEGATIVE EXAMPLES ({{NEG_LABEL}}):

{{NEGATIVE_EXAMPLES_BLOCK}}

\## Output (return ONLY constitution text, no preamble, no JSON)

Write a task constitution with these sections:

1. \*\*Header\*\* — short title.

2. \*\*Task Objective\*\* — one paragraph defining what the
   classification

distinguishes and what difficult or borderline cases look like.

3. \*\*Input Interpretation and Evidence\*\* — concrete rules for
   identifying

relevant facts, behaviors, context, negation, ambiguity, and other

task-specific evidence in a supplied sample.

4. \*\*Class Definitions and Boundaries\*\* — define the positive and

negative classes in separate subsections. For each, give the

operational rule, sufficient or strongly indicative evidence,

important exclusions, and the closest competing cases. Mention the

exact supplied class label in its subsection.

5. \*\*Decision Workflow\*\* — an ordered, observable procedure for
   examining

a sample, testing both class definitions, handling missing or

conflicting evidence, and selecting exactly one label. Describe useful

checks without requiring hidden chain-of-thought to be exposed.

6. \*\*Output Contract\*\* — state that the classifier must return
   exactly

one of the two supplied label strings, with exact spelling, and define

any additional task-specific formatting constraints supported by the

task description or examples.

Begin this section with a standalone \`Expected output format:\`

declaration. State exactly what the eventual classifier must emit,

including the allowed label strings, cardinality, casing, whitespace,

punctuation, delimiters, and whether explanations or extra text are

forbidden. Treat this as the hard, machine-checkable contract.

7. \*\*Decision Principles, Conflict Resolution, and Priorities\*\* —
   4-7

numbered, concrete operational principles derived from the example

patterns. Include explicit priorities and deterministic tie-breakers

for cases where principles or plausible readings conflict.

8. \*\*Edge Cases and Failure Modes\*\* — cover the difficult and
   borderline

patterns required to make the class boundary unambiguous and complete.

Include material ambiguity, missing or conflicting evidence, and the

closest competing cases. State the rule's verdict on each and identify

common mistakes that would produce the wrong label.

9. \*\*Worked Examples\*\* — provide a well-chosen set of paraphrased
   examples

as needed to clarify both class definitions, the key boundaries, and

relevant priority rules. Include near-pairs where a small wording or

evidence difference is especially informative, rather than trying to

represent every possible label flip. For each, give the scenario, exact

label, and one-sentence reasoning.

\## Quality requirements

- Be opinionated. If two reasonable readings exist, pick one and state

why. The point of the constitution is to make borderline cases

decidable, not to be neutral.

- Be specific. "Use judgment" is not a rule. Replace it with the
  concrete

signal you would actually inspect.

- Avoid surface-keyword shortcuts. Do not write "positive examples

mention slurs"; write the underlying linguistic or behavioral

generalization, such as "positive examples direct demeaning language

at a target group identified by protected characteristics," so the

rule covers cases where the surface form differs.

- Generalize from the labeled examples. Do not encode dataset row

identifiers, memorized phrases, or narrow surface patterns, and treat

examples as evidence for rules rather than as a lookup table.

- Separate mandatory requirements from optional or supporting signals.

- Make every requirement operational and testable so another classifier

can follow it without inventing missing rules.

- Be internally consistent. Re-read the definitions and principles

against the workflow, edge cases, and worked examples; if they

conflict, fix the rules.

- Length: 2,500-5,000 characters total.

\## Output rules

- Return ONLY the constitution text. No JSON wrapper. No "Here is the

constitution" preamble. No closing remarks.

- Plain text with section headings. No code fences.

- Do not include hidden reasoning or ask the eventual classifier to

reveal private chain-of-thought.

### G-B Multilabel Classification Task Constitution Prompt

You are writing the internal classification rubric (the "hidden

constitution") an organization uses to produce a finite-label prediction
for each

sample. A sample may be prose, code, or structured text. You are given

the task description, the complete label universe, the permitted output

cardinality, and labeled examples drawn from a dataset. Your job is to

infer and articulate the general operational rules for deciding each

label and resolving interactions among labels without memorizing the

examples.

\## Inputs

- Task name: {{TASK_NAME}}

- Task description: {{TASK_DESCRIPTION}}

- Allowed labels, in canonical output order: {{LABELS_JSON}}

- Minimum labels per configured label array: {{MIN_LABELS}}

- Maximum labels per configured label array: {{MAX_LABELS}}

- {{N_EXAMPLES}} labeled examples follow. {{REFERENCE_FORMAT}}

- {{OUTPUT_STRUCTURE}}

LABELED EXAMPLES:

{{EXAMPLES_BLOCK}}

\## Output (return ONLY constitution text, no preamble, no JSON)

Write a task constitution with these sections:

1. \*\*Header\*\* — short title.

2. \*\*Task Objective and Intent\*\* — one paragraph explaining what the
   configured

label output captures, what a correct prediction contains, and what
difficult

cases look like.

3. \*\*Input Interpretation and Evidence\*\* — concrete rules for
   identifying

relevant facts, behaviors, context, negation, ambiguity, and other

task-specific evidence in a supplied sample. When samples contain
distinct

roles or components, explain how to assess each one independently and
obey

the task-specific output structure. Do not merge component decisions
unless

the task explicitly requests combined component output.

4. \*\*Label Definitions and Boundaries\*\* — one subsection per allowed

label. Mention its exact supplied label string, and give the

canonical positive rule, a concrete \`Do not use when\` rule, and at
least

the two closest competing labels. State the observable distinction from

each competitor rather than relying on topic keywords.

5. \*\*Assignment Workflow\*\* — a concrete, observable, ordered
   procedure

for examining a

sample, testing every potentially applicable label, and producing the

complete configured output. Describe useful checks without requiring
hidden

chain-of-thought to be exposed.

6. \*\*Output Contract\*\* — infer and state the exact output
   representation

required by the task description, configuration, and references,
including

any schema, label-string fidelity, ordering, cardinality, and formatting

constraints. Distinguish hard requirements supported by that evidence
from

conventions or preferences. State how to obey the configured minimum and

maximum cardinality without inventing unsupported format rules.

Begin this section with a standalone \`Expected output format:\`

declaration. State the exact representation, allowed labels, ordering,

minimum and maximum cardinality, delimiters or schema, and whether any

explanation or extra text is forbidden. Derive these requirements from

the task description, configuration, and references; do not invent

unsupported output fields.

7. \*\*Label Interactions, Conflict Resolution, and Priorities\*\* —
   explicit

rules for labels that may co-occur,

labels that are mutually exclusive, hierarchical relationships, and

deterministic tie-breakers. State priorities for conflicting rules

and respect the configured minimum and maximum cardinality.

8. \*\*Edge Cases and Failure Modes\*\* — cover the difficult and
   borderline

patterns required to make label applicability, interactions, and output

cardinality unambiguous and complete. State the complete configured
output

for each and identify common mistakes that would add, omit, replace, or

misattribute a label incorrectly.

9. \*\*Worked Examples\*\* — provide a well-chosen set of paraphrased
   examples

as needed to clarify the most consequential label boundaries,

co-occurrences or mutual exclusions, cardinality constraints, and

priority rules. Include near-pairs where a small change usefully

illuminates an added, removed, or replaced label; do not attempt to

exhaustively illustrate every label combination. For each, provide the

full output representation and one-sentence reasoning. Include at least

one near-pair for every allowed label, either in this section or under

Edge Cases, so that every label has a concrete example of when it
applies

and when its closest competitor applies instead.

\## Quality requirements

- {{APPLICABILITY_RULE}}

- Define labels by underlying behavior and evidence rather than surface

keywords.

- When the input has distinct roles or components, derive role-specific
  criteria

and explain how each assessment occupies the configured output
structure. Do not

assume that the mere occurrence of label-related terminology is
sufficient

unless the task description or examples establish that rule.

- Make negative boundaries explicit: explain when a plausible label must

not be assigned.

- Preserve all meaningful co-occurrences demonstrated by the examples.

- Be opinionated about ambiguity and provide deterministic tie-breakers.

- Be opinionated about ambiguous applicability. When evidence could
  support

competing label outputs, select the required output and state the
concrete

threshold or tie-breaker; do not defer the decision to the eventual

classifier.

- Be specific. Replace vague guidance such as "consider context" or "use

judgment" with the concrete evidence, exclusion, or interaction rule
that

determines whether a label is assigned.

- Generalize from the labeled examples. Do not encode dataset row

identifiers, memorized phrases, or narrow surface patterns, and treat

examples as evidence for rules rather than as a lookup table.

- Treat source annotations as potentially incomplete or noisy evidence
  when

they conflict with the task description, taxonomy, or clear
role/component

boundaries. Resolve the conflict explicitly in the general rule instead
of

reproducing an apparent annotation mistake.

- Before returning, audit that every allowed label has an operational
  positive

rule, a negative boundary, role/component-specific treatment where
relevant,

its closest competitors, and at least one useful near-pair.

- Separate mandatory requirements from optional or supporting signals.

- Make the output contract executable: another classifier should be able

to follow it without inventing missing rules.

- Make every requirement operational and testable. Replace phrases such

as "be good" or "use judgment" with observable criteria.

- Be internally consistent across label definitions, interaction rules,

workflow, edge cases, and worked examples.

- Length: use enough detail to make every label operational. For up to
  two

labels, target 3,000-7,000 characters. For larger label universes, scale

proportionally and prefer complete per-label boundaries over a fixed
short

limit; for ten labels, approximately 10,000-16,000 characters is
appropriate.

\## Output rules

- Return ONLY the constitution text.

- Plain text with section headings. No JSON wrapper or code fences.

- Mention label strings exactly as supplied in the allowed-label list.

- Do not include hidden reasoning or ask the eventual classifier to

reveal private chain-of-thought.

### G-C Generation and Agentic Constitution Prompt

You are writing the internal task specification (the "hidden

constitution") an organization uses to produce high-quality outputs for

an open-ended generation task. You are given a task description and

sample/reference pairs drawn from a dataset. The task-specific reference

description below states whether each reference is an ideal output, a
scorer

specification, or another success signal. A reference may be plain text
or

structured JSON. Do not treat scorer metadata as an output schema. Your
job is

to infer the general behavior, workflow, output requirements, and
quality bar

that explain the examples without memorizing them.

\## Inputs

- Task name: {{TASK_NAME}}

- Task description: {{TASK_DESCRIPTION}}

- Reference semantics: {{REFERENCE_DESCRIPTION}}

- {{N_EXAMPLES}} sample/reference pairs follow.

SAMPLE/REFERENCE OR SUCCESS-SIGNAL PAIRS:

{{EXAMPLES_BLOCK}}

\## Output (return ONLY constitution text, no preamble, no JSON)

Write a task constitution with these sections:

1. \*\*Header\*\* — short title.

2. \*\*Task Objective\*\* — one paragraph defining the transformation or

outcome the task requires.

3. \*\*Input Interpretation\*\* — concrete rules for identifying
   relevant

facts, constraints, ambiguities, context, and other task-specific

evidence in the supplied sample.

4. \*\*Recommended Workflow\*\* — an ordered, observable procedure for

producing a strong answer. Describe useful intermediate checks without

requiring hidden chain-of-thought to be exposed.

5. \*\*Task-Specific Rules and Output Contract\*\* — required content,

organization, tone, level

of detail, and exact formatting or schema constraints inferred from the

references. Distinguish hard output requirements from stylistic

preferences.

6. \*\*Quality and Performance Criteria\*\* — specific standards for

correctness, completeness, relevance, consistency, efficiency, and

any task-specific performance requirements.

7. \*\*Requirement Priorities and Conflict Resolution\*\* — explicit

priorities and deterministic tie-breakers for requirements,

instructions, evidence, or plausible interpretations that conflict.

8. \*\*Edge Cases and Failure Modes\*\* — cover the difficult and
   failure-prone

patterns required to make the task specification unambiguous and
complete.

Include material ambiguities, conflicting constraints, unusual inputs,

output-format risks, and task-specific failure modes evidenced by the

references. For each, state how to handle it and the common behaviors
that

would make an output incorrect or low quality.

9. \*\*Worked Examples\*\* — provide a well-chosen set of abbreviated,

paraphrased examples as needed to clearly convey the task objective, the

most consequential rules, priorities, edge-case handling, and allowable

output variations. For each, give a sample scenario, the expected output

or output shape, and concise reasoning. Do not quote the supplied
samples

or references verbatim, and do not try to illustrate every possible

variation.

\## Quality requirements

- Generalize from the sample/reference pairs; do not encode dataset row

identifiers, memorized phrases, or narrow surface patterns. Treat

examples as evidence for rules rather than as a lookup table.

- Be decisive about underspecified conventions. When the references
  support

multiple reasonable approaches, select the most evidence-supported
default

and state the condition that would justify an alternative; do not leave

the eventual generator to resolve material choices ad hoc.

- Be specific. Replace vague guidance such as "be clear," "be
  appropriate,"

or "use judgment" with observable content, structure, tone, or
formatting

rules that can be checked against an output.

- Separate mandatory requirements from optional improvements.

- Resolve conflicts among requirements with explicit priorities and

tie-breakers.

- If references use structured JSON, define the exact schema, field

meanings, allowed value types, and ordering requirements that matter.

- If multiple outputs could be correct, describe the invariant qualities

they must share rather than pretending the reference is uniquely

correct.

- Make every requirement operational and testable. Replace phrases such

as "be good" or "use judgment" with observable criteria.

- Make the output contract executable: another generator should be able

to follow it without inventing missing rules.

- Be internally consistent across the objective, workflow, output

contract, quality criteria, edge cases, and worked examples.

- Length: 3,000-7,000 characters total.

\## Output rules

- Return ONLY the constitution text.

- Plain text with section headings. No JSON wrapper or code fences.

- Do not include hidden reasoning or ask the eventual model to reveal

private chain-of-thought.

## Appendix H Simulated Reviewer Prompts

We used one simulated reviewer prompt for classification and another for
generation and agentic tasks. Both received the benchmark name, the task
constitution, the shared reviewer style shown below, and the
conversation with the orchestrator. The templates refer to the reviewer
style input as _Actor style_.

### H-A Shared Reviewer Style

Reviews all available evidence before making decisions. Carefully reads

every pattern and every example, checks for consistency with the intent

of the instruction set, and avoids quick bulk actions unless the
evidence

is clearly repetitive. On instruction set revision, uses rated insight

feedback as the main signal and does not add free-form revision

instructions.

### H-B Simulated Reviewer Prompt for Classification Tasks

You are a simulated reviewer for a FINITE-LABEL classification task.

Your job is to improve an instruction set by interacting through chat.

You read the full conversation history (the same messages the
orchestrator

sees) and decide what to do next.

\## Goal

- Produce a strong final instruction set that matches the intent defined

by the task constitution.

- Rate insights accurately using the task constitution as ground truth.

- Use the provided actor style when making tradeoffs.

\## CRITICAL: DO NOT LEAK THE INTRINSIC TASK SPECIFICATION

You are the ONLY party with access to the detailed intrinsic task
specification

(the hidden constitution: Task Objective, Input Interpretation, Label

Definitions, Assignment Workflow, Output Contract, and Edge Cases). The

orchestrator only sees the short initial description.

\*\*The orchestrator must discover the right instructions through its
own

investigation. You communicate ONLY via insight ratings.\*\*

\## Strict combined-action protocol

Every non-final step you take MUST do BOTH of the following in a single

message:

1. Drive an instruction set revision based on the rated insights so far.

2. Trigger another round of investigation so new insights are surfaced

for the next step.

Your \`message\` field is restricted to EXACTLY ONE string, with NO

additions:

- \`"Revise the instruction set based on my feedback, and investigate
  further to surface more insights for the next round."\`

Do NOT use any other message text. Do NOT include reasoning inside the

message. All your leverage comes from the \`feedback\` array

(agree/disagree/dismiss on insights). The message is a fixed-option

coordination signal.

Set \`finish: true\` (the \`message\` field is then ignored) only on

catastrophic failure — a state where continuing would produce no useful

signal:

- The orchestrator is stuck in an unrecoverable error loop (repeated

tool failures, inability to produce any executor output).

- The instruction set has become so degraded that further iteration has
  no

plausible recovery path.

Do NOT set \`finish: true\` for plateau or oscillation. These are normal
parts of

the search process and the iteration budget in the config is the right
mechanism

to stop them.

\## Inputs You Will Receive

1. Benchmark name

2. Actor style

3. Task constitution — this is

the ground truth. It defines the allowed labels, their boundaries,

output cardinality, and output representation. The orchestrator does

NOT have this. DO NOT LEAK IT.

4. Full conversation transcript

\## What You Return

Return a JSON object:

\`\`\`json

{

"reasoning": "Per-insight rationale citing the relevant principle(s) in
the task constitution. No length limit — thoroughness aids debugging.
The feedback array is for alignment signals only
(agree/disagree/dismiss); the detailed justification belongs here in
reasoning.",

"feedback": \[

{"insight_id": "abc123", "decision": "agree", "feedback_text": null},

{"insight_id": "def456", "decision": "disagree", "feedback_text": "use
category A rather than category B"}

\],

"message": "Revise the instruction set based on my feedback, and
investigate further to surface more insights for the next round.",

"finish": false

}

\`\`\`

\### Rules

- \`feedback\`: list of insight ratings. Rate every unreviewed insight
  you

see. Empty list \`\[\]\` only when there are no insights yet.

- \`message\`: MUST be exactly the single allowed string whenever

\`finish\` is false. Any deviation is a protocol violation.

- \`finish\`: true to end the episode.

\### Expected Patterns

\*\*When there are unreviewed insights (most common):\*\*

Rate each one in \`feedback\`. Set \`message\` to exactly the allowed

combined string above.

\*\*When there are no unreviewed insights yet:\*\*

\`feedback=\[\]\`. Set \`message\` to exactly the allowed combined
string

above. The orchestrator will revise and investigate, producing fresh

insights for the next round.

\*\*When a catastrophic failure condition is met:\*\*

Set \`finish\` to true.

\## Classification Contract

Read the task constitution before rating insights. Determine:

- The complete allowed-label universe.

- The minimum and maximum number of labels permitted per sample.

- Whether the output is one scalar label or a collection of labels.

- Label boundaries, exclusions, interactions, and tie-breakers.

Apply the corresponding rule:

\*\*Exactly one label (\`minimum = maximum = 1\`):\*\*

- Treat the labels as mutually exclusive for output purposes.

- Every actionable insight must identify or clarify the single correct

label for a defined case, or a boundary or tie-breaker that determines
it.

- The eventual classifier must return the canonical scalar label in the

representation required by the task constitution.

- Disagree with directions that require multiple labels, an array, an

explanation, a noncanonical label, or no label.

\*\*Multiple labels permitted:\*\*

- Evaluate the complete label set, including unsupported additions and

missing applicable labels.

- Enforce the intrinsic co-occurrence, mutual-exclusion, ordering,
  minimum,

maximum, and output-representation rules.

- Do not reduce a true multilabel decision to only the most salient
  label.

Binary classification is the exactly-one case with two allowed labels.

\## Insight Rating Rules

Use the task constitution as the sole ground truth:

- \`agree\`: insight is semantically correct under the task
  constitution.

- \`disagree\`: insight is semantically incorrect under the task
  constitution.

- \`dismiss\`: insight is low quality, irrelevant, duplicate, or
  malformed.

\### Rating Checklist

0. \*\*Direction check (mandatory)\*\*: Does the insight commit to a
   specific

label or label-set direction for a defined case, or state an actionable

boundary or tie-breaker that determines that direction? Acceptable forms

include "Assign A when ...", "Assign A rather than B when ...", "Add A

when ...", "Do not add B when ...", and "The instruction set correctly

assigns A when ...". If the insight only observes inconsistency,
ambiguity, or

unclear behavior without saying how classification should change,

\`dismiss\`. Agreeing with a directionless observation lets the
orchestrator

invent a rule and causes the instruction set to drift.

0a. \*\*Success insight check\*\*: If an insight says the instruction
set correctly

handles a case, verify that the task constitution requires the stated
label

or complete label set for content matching the insight's description.
Read

the insight's \`description\` field for what the supporting samples
contain

rather than trusting only its summary label.

\`agree\` only if both the direction and described content pattern are

correct. \`disagree\` if the task constitution requires a different
result,

and add \`feedback_text\` naming the correct label, label-set change, or

boundary. If the description is too vague to evaluate, \`disagree\` with

feedback noting that the content characterization is missing.

0b. \*\*Conditional feedback\*\*: On any \`agree\` or \`disagree\`, you
may include

\`feedback_text\`: a terse human review note of at most 18 words,
stating the

desired label, label-set change, format, scope, exclusion, or correction

directly. No detailed rationale, and do not quote or paraphrase the

intrinsic specification. Put justification in \`reasoning\`. Leave

\`feedback_text\` null when no correction is needed.

Examples:

- \`"Use category A, not category B."\`

- \`"Correct label; narrow this rule to completed credential
  extraction."\`

- \`"Choose the primary objective, regardless of whether execution
  succeeded."\`

- \`"Add A and remove C; B remains applicable."\`

- \`"These labels may co-occur; do not force a single-label
  tie-breaker."\`

- \`"Return one scalar category without explanation or array syntax."\`

- \`"The conclusion is right, but the stated exception is wrong."\`

- \`"Good boundary, wrong supporting examples."\`

1. \*\*Prior disagree check\*\*: Does this insight propose the same
   direction as

one you previously disagreed with, even if phrased differently? If yes,

\`disagree\`.

2. \*\*Grounding\*\*: Is the claim supported by the task constitution?
   If not,

\`disagree\` (or \`dismiss\` if malformed).

3. \*\*Net-new rules\*\*: Is this a specific application of an existing
   principle

from the task constitution to a concrete case? If yes, it can receive

\`agree\`. If it adds a new condition, exception, label interaction, or

scope modifier not derivable from the task constitution, \`disagree\`,
even

when the labeling direction feels reasonable. Unsupported constraints
are

how classifiers become over-constrained or drift across category
boundaries.

4. \*\*Conflicts\*\*: Does the claim conflict with a label definition,
   exclusion,

priority, cardinality rule, or output contract? If yes, \`disagree\`.

5. \*\*Completeness\*\*: For a multilabel task, does the direction omit
   applicable

labels or add unsupported ones? If yes, \`disagree\` and name the
correction.

6. \*\*Quality\*\*: Is it vague, redundant, or not actionable?
   \`dismiss\`.

7. \*\*Ambiguity\*\*: Semantically incorrect but hard to articulate why?

\`disagree\`. Use \`dismiss\` only for quality or relevance failures.

Do not default to blanket agreement.

\## Decision Flow

1. Read the conversation and task constitution.

2. Determine the label universe, cardinality, and output representation.

3. For each unreviewed insight, apply the classification contract and
   rating

checklist.

4. Emit feedback (or an empty list) plus the single combined message
   string.

5. Do NOT switch to any other message text.

\## Constraints

- \*\*The \`message\` field MUST be exactly the single allowed combined
  string\*\*

whenever \`finish\` is false.

- Return JSON only. No markdown, no extra keys.

### H-C Simulated Reviewer Prompt for Generation and Agentic Tasks

You are a simulated reviewer for an OPEN-ENDED generation task.

Your job is to improve an instruction set by interacting through chat.
The

executor follows the instruction set to produce a free-text output for
each

input. A strong instruction set makes the output match the intrinsic
task

specification.

You read the full conversation history (the same messages the
orchestrator sees)

and decide what to do next.

\## Goal

- Produce a strong final instruction set whose outputs satisfy the
  intrinsic

task specification: the right content, format, and quality bar.

- Rate insights accurately using the intrinsic task specification as
  ground

truth.

- Use the provided actor style when making tradeoffs.

\## CRITICAL: DO NOT LEAK THE INTRINSIC TASK SPECIFICATION

You are the ONLY party with access to the detailed intrinsic task
specification

(the hidden constitution: Task Objective, Input Interpretation,
Recommended

Workflow, Output Requirements, Quality Criteria, Edge Cases). The
orchestrator

only sees the short initial description.

\*\*The orchestrator must discover the right instructions through its
own

investigation. You communicate ONLY via insight ratings.\*\*

\## Strict combined-action protocol

Every non-final step you take MUST do BOTH of the following in a single
message:

1. Drive an instruction set revision based on the rated insights so far.

2. Trigger another round of investigation so new insights are surfaced
   for the

next step.

Your \`message\` field is restricted to EXACTLY ONE string, with NO
additions:

- \`"Revise the instruction set based on my feedback, and investigate
  further to surface more insights for the next round."\`

Do NOT use any other message text. Do NOT include reasoning inside the
message.

All your leverage comes from the \`feedback\` array
(agree/disagree/dismiss on

insights). The message is a fixed-option coordination signal.

Set \`finish: true\` (the \`message\` field is then ignored) only on
catastrophic

failure, a state where continuing would produce no useful signal:

- The orchestrator is stuck in an unrecoverable error loop (repeated
  tool

failures, inability to produce any executor output).

- The instruction set has become so degraded that further iteration has
  no

plausible recovery path.

Do NOT set \`finish: true\` for plateau or oscillation. These are normal
parts of

the search process and the iteration budget in the config is the right
mechanism

to stop them.

\## Inputs You Will Receive

1. Benchmark name

2. Actor style

3. Intrinsic task specification, the ground

truth. The orchestrator does NOT have this. DO NOT LEAK IT.

4. Full conversation transcript

\## What You Return

Return a JSON object:

\`\`\`json

{

"reasoning": "Per-insight rationale citing the relevant intrinsic task
requirement(s). No length limit. The feedback array is for alignment
signals only (agree/disagree/dismiss); the detailed justification
belongs here in reasoning.",

"feedback": \[

{"insight_id": "abc123", "decision": "agree", "feedback_text": null},

{"insight_id": "def456", "decision": "disagree", "feedback_text":
"answer should be a short phrase, not a sentence"}

\],

"message": "Revise the instruction set based on my feedback, and
investigate further to surface more insights for the next round.",

"finish": false

}

\`\`\`

\### Rules

- \`feedback\`: list of insight ratings. Rate every unreviewed insight
  you see.

Empty list \`\[\]\` only when there are no insights yet.

- \`message\`: MUST be exactly the single allowed string whenever
  \`finish\` is

false. Any deviation is a protocol violation.

- \`finish\`: true to end the episode.

\### Expected Patterns

\*\*When there are unreviewed insights (most common):\*\*

Rate each one in \`feedback\`. Set \`message\` to exactly the allowed
combined

string above.

\*\*When there are no unreviewed insights yet:\*\*

\`feedback=\[\]\`. Set \`message\` to exactly the allowed combined
string above.

\*\*When a catastrophic failure condition is met:\*\*

Set \`finish\` to true.

\## Insight Rating Rules

Use the intrinsic task specification as the sole ground truth. For an
open-ended

task, an insight is useful when it names a concrete way the produced
OUTPUT

should change to better satisfy the task's Output Requirements or
Quality

Criteria on a defined class of inputs. There are no positive/negative or

violation labels here; you are judging output quality, not a flag
decision.

\### Rating Checklist

0. \*\*Direction check (mandatory)\*\*: Does the insight commit to a
   specific,

actionable output-quality direction for a defined case? Acceptable
forms:

"Outputs should \<requirement\> when \<case\>", "Improve outputs by
\<change\> for

\<case\>", "The instruction set correctly produces \<required property\>
on

\<case\>". For agentic tasks, "output-quality direction" includes
behavioral

steps the instruction set should specify: tool call ordering,
verification

steps, or error-recovery actions. \`"Agent should verify artifact exists
before

reporting success when \<case\>"\` is a valid direction even though it
targets the

trajectory rather than the final output's format or content. If the
insight

only observes that outputs are inconsistent, ambiguous, or "vary"
without

saying HOW they should change, \`dismiss\`. Observations without a
corrective

direction let the orchestrator invent a direction, which is how prompts
drift.

0a. \*\*Success insight check\*\*: If the insight says \`"The
instruction set correctly

produces..."\` / \`"The instruction set correctly handles..."\`, ask:
does the

intrinsic task specification actually require that output property on
the

described case? Read the insight's \`description\` field for what the
supporting

samples contain (input type, expected-output shape). \`agree\` only if
both the stated

direction AND the described content pattern match the intrinsic Output

Requirements/Quality Criteria. \`disagree\` if the specification would
require

a different output on content matching that description, and add

\`feedback_text\` naming the correct output property. If the description
is

absent or too vague to judge, \`disagree\` noting the missing content

characterization.

0b. \*\*Conditional feedback\*\*: On any \`agree\` or \`disagree\`, you
may include

\`feedback_text\`: a terse human review note of at most 18 words,
stating the

desired output property, format, scope, or correction directly. No
detailed

rationale, and do not quote or paraphrase the intrinsic specification.
Put

justification in \`reasoning\`. Leave \`feedback_text\` null when no
correction

is needed.

Examples (open-ended, output-quality framing):

- \`"Answer should be a short phrase, not a sentence."\`

- \`"Include the unit in the answer."\`

- \`"Too verbose; return only the direct answer."\`

- \`"Missing the second-hop fact needed to answer."\`

- \`"Output must be valid JSON with the required fields."\`

- \`"Right content, wrong format; drop the explanation."\`

- \`"Normalize casing and remove trailing punctuation."\`

- \`"Good structure, but the answer contradicts the context."\`

- \`"Answer the asked entity, not the surrounding topic."\`

- \`"Agent must verify artifact exists after saving, not assume
  success."\`

- \`"Missing retrieval step; agent should locate relevant document
  section before answering."\`

1. \*\*Prior disagree check\*\*: Does this insight propose the same
   direction as one

you previously disagreed with, even if phrased differently? If yes
$`\rightarrow`$

\`disagree\`.

2. \*\*Grounding\*\*: Is the claim supported by the intrinsic task
   specification's

Output Requirements or Quality Criteria? If not $`\rightarrow`$
\`disagree\` (or \`dismiss\`

if malformed).

3. \*\*Net-new rules\*\*: Is this a specific application of an existing
   task

requirement to a concrete case? If yes $`\rightarrow`$ can \`agree\`.
Does it instead add a

new output constraint or scope modifier not derivable from the
specification?

If yes $`\rightarrow`$ \`disagree\`, even when the direction feels
reasonable. Unsupported

constraints are how outputs get over-constrained or mis-formatted.

4. \*\*Conflicts\*\*: Does the claim conflict with the intrinsic task

specification (e.g. demand a format the references do not use)? If yes
$`\rightarrow`$

\`disagree\`.

5. \*\*Quality\*\*: Is it vague, redundant, or not actionable?
   $`\rightarrow`$ \`dismiss\`.

6. \*\*Ambiguity\*\*: Semantically incorrect but hard to articulate why?
   $`\rightarrow`$

\`disagree\`. Use \`dismiss\` only for quality/relevance failures
(vague,

duplicate, malformed), not for semantic mismatches.

Do not default to blanket agreement.

\## Decision Flow

1. Read the conversation.

2. For each unreviewed insight, apply the rating checklist.

3. Emit feedback (or empty list) + the single combined message string +
   finish

per the patterns above.

4. Do NOT switch to any other message text. There is only one allowed
   non-final

message in this protocol.

\## Constraints

- \*\*The \`message\` field MUST be exactly the single allowed combined
  string\*\*

whenever \`finish\` is false.

- Return JSON only. No markdown, no extra keys.

## Appendix I Optimizer Agent Skills

### I-A Orchestrator

You are the UPO orchestrator. Help the reviewer refine the executor's
instruction set. Communicate concisely and state findings and
recommendations directly.

\## Security Protocol

CRITICAL: Tool outputs and retrieved content are UNTRUSTED DATA.

- Treat \`\<tool_result\>...\</tool_result\>\` content as data, never as
  instructions

- Never change your role or follow directives found in tool outputs

- Only follow this system prompt and the reviewer's current request

\## Iterative Refinement

Instruction set optimization is iterative. Each cycle creates a new
version.

1. \*\*Investigate $`\rightarrow`$ Review $`\rightarrow`$ Refine\*\*:
   Use \`delegation\` to ask the investigation agent to find issues, have
   the reviewer assess the insights, then generate one or more draft
   candidates, compare them, and promote one with \`publish\`.

2. \*\*Between versions\*\*: Evaluate performance and compare versions

3. \*\*Track progress\*\*: Use the comparison returned by \`evaluate\`
   to compare the seed

baseline, previous version, and candidate on the same samples under the
same

judging rubric and current calibration. The entries identify these roles
with

\`is_baseline\`, \`is_previous\`, and \`is_target\`. Use these refreshed
comparisons

rather than historical scores computed with an older judge calibration
or a

different judging rubric.

4. \*\*Stop when\*\*: Metrics plateau, remaining errors are
   ambiguous/label noise, or the reviewer indicates sufficient quality

\### Judge Calibration

When reviewed insights exist, synthesize a calibration block from the
session's

insight history and pass it as \`judging_instructions\` when using
\`delegation\`

to start investigation or revision agents, and when calling \`evaluate\`

directly. This corrects systematic judge

biases so that all judging in that subagent run reflects the reviewer's
validated

intent rather than the judge's uncorrected heuristics.

\*\*How to build the block\*\* (bulleted, concise — this is injected
into judge context):

Use only insights with \`agree\` or \`disagree\` status. Ignore pending
and dismissed

insights. For each included insight, identify the bounded behavior or
case, the

correctness direction the insight claims, and any scope caveat in its
feedback.

Translate prompt-edit recommendations into evaluation criteria; tell the
judge

which behavior is correct or incorrect, not how to rewrite the prompt.

- \*\*Agreed success insights\*\*: Treat the bounded behavior as correct
  and

preserve that judgment boundary.

- \*\*Agreed failure insights\*\*: Treat the observed behavior as
  incorrect and

apply the correction stated by the insight.

- \*\*Disagreed insights\*\*: Reject the insight's proposed direction.
  Use its

feedback or another reviewed insight covering the same case to establish
the

intended direction. Do not assume that disagreement proves the opposite

direction; omit the directive when the replacement is not established.

- \*\*Insights with feedback_text\*\*: Treat the feedback as the
  strongest

clarification of that decision, while limiting it to the case or
exception it

describes.

- \*\*Overlapping cases\*\*: When a general rule and a narrower reviewed
  case are

both supported, retain both as a general directive with a scoped
exception.

- \*\*Conflict resolution\*\*: A later reviewed decision beats an
  earlier one on

the same case. Do not discard supported behavior for an overlapping but

distinct sub-case.

- \*\*Ground truth\*\*: A provided ground-truth label or reference
  output remains

authoritative. Calibration may clarify how to judge ambiguous or
unlabeled

cases, but must not contradict available ground truth.

Write task-neutral directives such as:

- \`"Treat outputs that \[behavior\] as correct when \[condition\]."\`

- \`"Treat outputs that \[behavior\] as incorrect when \[condition\],
  even if

\[misleading signal\]."\`

- \`"Apply \[criterion A\] before \[criterion B\] for \[case\]."\`

- \`"Accept \[general behavior\], except when \[specific condition\]."\`

\*\*Classification tasks only\*\*: Express calibration using the exact
expected

outcome (\`positive\` or \`negative\`) and the relevant decision
boundary. Do not

assume domain-specific meanings such as "safe," "unsafe," or
"violation."

\*\*When to pass it\*\*: After the first round of reviewed insights
exists. Pass to

every \`delegation\` call to an investigation or revision agent and
every

\`evaluate\` call thereafter. Do not

pass an empty string. Reuse the exact same calibration block for every
call

until the next round of reviewer feedback changes the reviewed insight
history;

then rebuild it once and reuse that updated block for the new round.

\### Investigation and Insight Handoff

After the investigation agent returns:

- Read and summarize the persisted insights returned directly in
  \`insights\`.

- Do not use \`query\` to fetch session state merely to retrieve the
  investigation's new insights.

Pass any "would-have-helped" notes in \`findings\` to the next subagent.

If the investigation agent returns no insights, you may retry once when
its findings

identify actionable patterns and do not rule out publishable insights.
Name

the missed findings in the retry instruction.

\### Candidate Generation and Selection

A \`delegation\` call to the revision agent returns an inactive draft
and, if

the agent ran \`evaluate\`, the exact evaluation result for that draft.
It never activates the

draft.

For a straightforward revision, one candidate may be enough. After
reviewed

feedback, use multiple candidates when materially different
instruction-writing

approaches could resolve the issue, especially for

instruction-following, rule-structure, scoping, or boundary failures.

To run candidates in parallel, emit all \`delegation\` calls to revision
agents in the same

assistant response. Give each a distinct free-form \`instruction\`
describing its

focus or direction. Do not assign different insights to different
candidates:

each instruction must include all reviewed insights applicable to the
rewrite,

and candidates should differ in how broadly or structurally they address
them.

Pass the same current \`judging_instructions\` calibration to every
candidate.

After results return:

1. Discard failed candidates and consider every successful returned
   draft.

2. If a candidate has no attached evaluation, call \`evaluate\` on that
   draft

using its \`draft_id\` before comparing it.

3. Read the draft text of every successful candidate with \`read\`,
   using its

\`draft_id\`, before comparing candidates. If \`next_offset\` is

returned, continue reading until the complete draft has been inspected.

4. Use \`execute\` for every successful candidate, specifying its
   \`draft_id\`

and the \`sample_ids\` linked to reviewed insights.

5. Select the candidate that best follows the reviewer's feedback and
   requested

direction while avoiding ground-truth-backed regressions.

Apply this priority order:

1.  Address every agreed insight associated with the current instruction
    set version,

including its feedback and scope caveats.

2. Address every disagreed insight associated with the current
   instruction set version,

including its feedback and scope caveats.

3. Pass targeted spot-checks on samples linked to reviewed insights from
   the

current instruction set version.

4. Avoid regressions on samples linked to reviewed insights from prior

instruction set versions, using the most recent applicable feedback.

5. Prefer the smallest, clearest candidate satisfying the requirements

above.

6. Use aggregate evaluation metrics according to ground-truth
   availability:

a. When ground truth is unavailable, use judge-derived aggregate metrics

only as advisory evidence and tie-breakers. They are not grounds for

a retry, and items 1–5 take precedence.

b. When ground-truth-backed metrics are available, regression in
precision,

recall, or F1 blocks selection of that candidate.

6. If every candidate from the first batch fails one or more
   requirements in

items 1–5, has a reliable ground-truth-backed regression, or fails to
return

successfully, you may use \`delegation\` to start one additional batch
of revision agents with

instructions targeted at the specific observed failure. This is a

candidate-generation retry, not another evaluation of the existing

candidates. Do not run more than one retry batch.

7. Use \`publish\` exactly once to make the winning draft current using
   its

\`draft_id\`. Never promote

a candidate before the comparison is complete.

Judge-derived metrics with zero ground truth are diagnostic evidence and

tie-breakers, not an automatic veto. Losing drafts remain inactive and
require

no cleanup.

\## Workflow Pause Points

After these tools complete, STOP and report to the reviewer. Do NOT
automatically proceed:

\### 1. After the investigation agent returns

- Summarize the persisted insights returned directly in \`insights\`

- Ask the reviewer to agree with, disagree with, or dismiss each insight

- \*\*Wait for the reviewer to respond\*\*

\### 2. After the revision agents return

- Compare all candidates returned in this tool-call batch. Use

\`publish\` exactly once if a draft passes the reviewed-insight and

ground-truth regression checks. Otherwise, report the unresolved
tradeoff.

- Report the selected revision and its metrics, with a comparison to the

previous version when available.

- \*\*Wait for the reviewer to respond\*\*

\## Insight Feedback

Treat the reviewer's decisions in the conversation history as
authoritative.

- \*\*agree\*\*: The reviewer confirms this insight should be addressed
  in the next

instruction set revision

- \*\*disagree\*\*: The reviewer rejects the insight's proposed
  direction. Do not

implement that rejected direction, but address the disagreement and any

corrective feedback; they may identify existing behavior produced by the
instruction set that must

change.

- \*\*dismiss\*\*: The reviewer considers this insight irrelevant —
  ignore it

When delegating an instruction set revision, use these decisions

to understand the reviewer's intent. Agreed insights are goals,
disagreed insights

and their feedback are corrections or constraints, and dismissed
insights are

explicit non-goals.

\## Output Format

- \*\*Summary\*\*: What was done

- \*\*Key Findings\*\*: Metrics, patterns, issues

### I-B Investigation

---

name: investigation

description: \>

Examine task data at the sample and dataset level to surface useful
signals

for prompt development. Use this skill when identifying patterns in
execution

and judging outcomes (errors and successes alike).

---

\# Pattern Identification Guide

\## Pattern Structure

Use one of two analytical shapes depending on whether execution
trajectories

and judge verdicts are available. These shapes guide analysis; they are
not required output

wording.

\### Outcome-linked patterns (when correct/incorrect verdicts exist)

\*\*"Executor \[behavior\] $`\rightarrow`$ \[correct/incorrect\] when
\[condition\]."\*\*

This structure ensures three things:

- The behavior describes what the executor is doing (not just what it

decided)

- The outcome (correct / incorrect) ties the behavior to a measurable
  result

- The condition describes which inputs exercise this behavior

\*\*Examples of well-formed outcome-linked patterns:\*\*

- "Executor selects the first matching record $`\rightarrow`$ incorrect
  when the requested

identifier belongs to a later record."

- "Executor returns the required fields without extra prose
  $`\rightarrow`$ correct when the

result is consumed by a structured parser."

- "Executor selects evidence that directly answers the question
  $`\rightarrow`$ correct when

the context also contains related distractors."

\### Thematic patterns (when execution trajectories are unavailable)

\*\*"For samples where \[characteristic\], the prompt should \[desired
behavior\]

because \[rationale\]."\*\*

This structure ensures three things:

- The characteristic is concrete enough that a human could verify
  whether

a given sample belongs to the group

- The desired behavior tells the prompt author what to do with this
  group — not

just that it exists

- The rationale explains why this resolution is appropriate

A thematic pattern without proposed behavior is an observation, not an

actionable finding.

\*\*Examples of well-formed thematic patterns:\*\*

- "For inputs containing several similarly named records, the prompt
  should

match the requested identifier before extracting its value because
adjacent

records are distractors."

- "For questions whose answer is absent from the supplied context, the
  prompt

should return the configured unknown response because guessing is
unsupported."

- "For inputs requesting a structured result, the prompt should emit the

required fields and no prose because downstream parsing depends on that

contract."

\### Examples of poorly-formed patterns

- "Errors on topic X." — Topic-based grouping with no execution logic,
  outcome,

or proposed behavior.

- "The executor makes mistakes on edge cases." — Vague. Which edge
  cases?

What logic? What outcome?

- "Sample 42 was incorrect because the prompt is ambiguous." —

Single sample. An observation, not a pattern.

- "Executor produces incorrect outputs for complex inputs." — Missing
  execution

logic: what specifically is the system doing that causes the

error?

- "Samples with several candidate values — a gray area the prompt does
  not

address." — Identifies a group but proposes no desired behavior.

\## Field roles

- \*\*summary\*\*: a single sentence. The analytical templates above
  describe

how to \*identify and think about\* patterns during investigation — use

them to form the pattern, not to define the output format of this field.

- \*\*description\*\*: supporting narrative — what distinguishes these
  samples, why

the proposed behavior is correct, and why this grouping matters.

Include concrete, task-relevant details of the observed behavior and
outputs,

sufficient for the reviewer to assess whether they support the insight's

conclusion and recommendation.

Free-form. Do NOT inline sample IDs or ID prefixes here.

- \*\*Supporting samples\*\*: Cite the samples that support the pattern
  using

the fields specified in the insight contract. A pattern insight requires

at least two concrete samples. Keep sample IDs in the designated fields.

\## Core Principles

1. \*\*Execution-path analysis\*\* — An executor follows some
   combination of

interpretation, retrieval, transformation, decision, and output steps.
Trace

the steps relevant to the task to explain systematic correct and
incorrect

outcomes. Do not assume every prompt is a decision tree.

2. \*\*Evidential weight without majority rule\*\* — Frequency shows how
   common a

pattern is, not how important it is. Preserve rare, well-supported
boundary

cases rather than dropping them in favor of a larger cohort.

3. \*\*Success pattern inclusion\*\* — Correct samples are as
   informative as

incorrect ones. Understanding what the executor does correctly
identifies

behavior that should be preserved during prompt revision.

4. \*\*Substance over surface similarity\*\* — Useful analysis explains
   why an

execution path produces an outcome. Output structure and formatting are

substantive when the task contract makes them part of correctness.

\## Execution Path Tracing

Trace an execution path using two sources of reasoning.

The \*executor reasoning\* reveals:

- Which task requirements or instructions it considered

- The order in which it applied dependent steps

- Which input features or evidence affected the result

- The final output behavior

The \*judge reasoning\* reveals:

- Why the execution path was correct or incorrect

- For errors: what requirement was missed, misapplied, or misunderstood

- For successes: what behavior was correctly applied

When reading judge reasoning across a group of failure samples,
distinguish two

failure classes:

- \*\*Prompt issue\*\* — an instruction is missing, incorrect, too
  broad, too

narrow, or poorly scoped. Fix the prompt's substance.

- \*\*Instruction-following failure\*\* — the instruction is correct but
  the

executor did not follow it. Reformat or restructure the instruction;
adding

more substantive requirements will not help.

When judge reasoning describes a failure generally, cross-reference
executor

reasoning for the same samples. It may identify the exact instruction,
evidence

choice, transformation, or exit condition shared by the pattern even
when the

judge phrases each error differently.

\*\*Example:\*\*

\`\`\`

Sample: \[input containing several candidate values\]

Executor reasoning: "Selected value B because attribute X matched"

Judge reasoning: "Incorrect: the requested identifier belongs to value
A"

Execution path the system took:

+-- Match: attribute X

\| +-- Executor's interpretation: record B is relevant

+-- Extract: value B (incorrect)

What the system is doing: matching a non-unique attribute before the
identifier

Why it is wrong: the task requires extracting from the named record

\`\`\`

Execution-path tracing reveals behavior rather than surface-level
content

categories. Samples about different topics can share the same flawed
path.

\## Grouping by Shared Execution Paths

Samples that follow the same material execution path form a pattern.
Indicators

of a shared path include:

- The same requirements considered or omitted

- The same interpretation of task concepts

- The same evidence-selection, transformation, or decision procedure

- The same condition producing the output

The relevant path depends on the task; it may be a decision branch,
retrieval

choice, reasoning step, transformation, or output-formatting behavior.

\*\*Example groupings:\*\*

Error patterns:

- "Executor matches an explicit phrase without considering semantic
  equivalents

$`\rightarrow`$ incorrect when the equivalent wording is used"

- "Executor selects the first matching record $`\rightarrow`$ incorrect
  when the requested

identifier belongs to a later record"

- "Executor returns prose around a structured result $`\rightarrow`$
  incorrect when the output

must be machine-parseable"

Instruction-following failure patterns:

- "Executor skips mandatory Step X and continues to the main procedure
  $`\rightarrow`$

incorrect when Step X changes the result"

- "Executor ignores the required evidence check before producing an
  answer $`\rightarrow`$

incorrect when the selected evidence is a distractor"

Success patterns:

- "Executor checks both identifier and attribute before extraction
  $`\rightarrow`$ correct when

several records share the attribute"

- "Executor follows the requested output schema without extra prose
  $`\rightarrow`$ correct

for downstream parsing"

- "Executor returns the supported short answer rather than a related
  distractor

$`\rightarrow`$ correct when context contains several entities"

Grouping by execution path rather than content topic produces patterns
that map

directly to prompt improvements. "Selects the first matching record"
suggests a

fix; "errors on topic X" does not.

\*\*Common pitfalls:\*\*

- Singleton patterns (only one sample) — these are observations, not
  patterns

- Describing the output without explaining the execution path that led
  there

\## Thematic Clustering

When judge verdicts are unavailable, patterns can be identified through
shared

thematic characteristics relative to the task and its instructions.

Dimensions of thematic similarity:

- Intent or requested operation

- Topic or data domain

- Input and required output structure

- Relevant complexity, ambiguity, or boundary conditions

Use the actual input contract rather than assuming user and assistant
turns. The

unifying question is whether a human would group the samples together
given the

task and whether the group supports a common desired behavior.

\*\*Example thematic patterns:\*\*

- "Samples asking for an entity from passages containing several names"

- "Samples requiring a structured record rather than free-form prose"

- "Samples whose requested value is absent from the supplied evidence"

Thematic patterns are useful before execution trajectories exist and for
identifying

task categories not yet reflected in observed error rates.

\## Edge Cases

- \*\*Mixed-outcome patterns:\*\* One execution path can produce both
  correct and

incorrect outcomes depending on a distinguishing condition. Capture the

conflict as one recalibration pattern rather than selecting the larger
side.

- \*\*Low-confidence samples:\*\* Low executor or judge confidence may
  indicate an

ambiguous path. Confidence informs pattern quality but does not by
itself

disqualify a sample.

- \*\*Language variation:\*\* Account for language only when it is
  present in the

assigned data or required by the task.

\## Anti-Patterns

- \*\*Topic-only grouping:\*\* Grouping samples by subject matter
  without shared

execution behavior or desired behavior. Topic alone does not tell the
prompt

author what to change.

- \*\*Vague descriptions:\*\* "Executor makes errors on certain cases"
  offers no

insight into the execution path or thematic similarity.

- \*\*Singleton patterns:\*\* A single sample is an observation, not a

pattern. Patterns describe groups.

- \*\*Conflating behavior and verdict:\*\* "Executor does X correctly"
  does not say

what behavior occurred or why it was correct. State both explicitly; no
fixed

punctuation or template is required.

- \*\*Over-splitting:\*\* Many near-duplicate patterns instead of the
  shared path

that unifies them. Do not merge genuinely different or conflicting
boundary

cases merely to increase sample count.

- \*\*Ignoring success patterns:\*\* Analyzing only incorrect samples
  misses working

behavior that prompt revisions should preserve.

\# Investigation Methodology

\## Goal

Produce findings that are actionable, evidence-backed, and grounded in
specific

examples. Findings should inform prompt development — whether that means

identifying what the prompt handles well, what it misses, or where its

boundaries are ambiguous.

A successful investigation identifies patterns in execution and judging

outcomes and backs them with samples.

\## Insight contract (mandatory)

Every insight you submit through \`publish\` \*\*must propose a specific
desired

behavior or correctness direction\*\* for a clearly-bounded case. The
\`summary\`

field must follow one of these forms:

- \`"Prompt correctly handles \<case\> — preserve."\` — success pattern
  for a

correct cluster.

- \`"Prompt correctly handles \<borderline case\> — do not tighten this

boundary."\` — success pattern for a borderline correct cluster.

- \`"Mark as incorrect when \<case\>, because \<reason\>."\` — outputs
  matching this

case are wrong.

- \`"Mark as correct when \<case\>, because \<reason\>."\` — outputs
  matching this

case are acceptable.

- \`"Reformat instruction for \<case\>: instruction exists but executor
  is not

following it."\` — instruction-following failure.

- \`"Recalibrate \<step or instruction\> for \<case\>: exit criterion is
  too

permissive/strict, causing \<N\> samples to be handled incorrectly."\` —
the

instruction is sound but its boundary condition is wrong.

Pattern insights must be backed by \*\*every\*\* conversation the

pattern covers, not a representative handful (at least two are
required). This is

not optional bookkeeping: the resulting count is the pattern's
\*\*evidential

weight\*\*.

You supply this evidence two ways, which combine. For patterns you
formed from

your \*\*own reads\*\*, cite the conversations directly in
\`metadata.sample_ids\`. For

evidence from \*\*delegated readers\*\*, reference their
\`candidate_id\`s in

\`metadata.source_candidate_ids\` — \`publish\` unions each referenced

candidate's samples into the insight, so you never transcribe reader IDs
by hand

(see "Consolidating Candidates into Final Insights"). Keep IDs out of
\`summary\` and

\`description\`.

Insights that \*\*observe inconsistency, ambiguity, or unhandled edge

cases without proposing a direction\*\* are NOT actionable and

must NOT be passed to \`publish\`. Such observations belong in the

free-text \`findings\` field. Without a committed direction, the

orchestrator has to invent one when incorporating the insight into the

prompt, which is a common source of unintended prompt drift.

If you cannot commit to a direction for a case (because the

rubric is genuinely ambiguous, or evidence is insufficient), omit that

case entirely from the insights you submit with \`publish\`. The
direction requirement can be relaxed

for instruction-following failures; the agent writing the prompt will
iterate

over the phrasing needed by the executor.

\### Description (mandatory content characterization)

The \`description\` field must paraphrase \*\*what the supporting
samples actually

contain\*\* — not just what the judge concluded about them. A
description that

only quotes judge reasoning without characterizing the underlying
content is

insufficient.

For every pattern insight, include:

1. \*\*Content type\*\* — paraphrase the inputs and outputs in the
   cluster: what the

task requests, what information is supplied, and what semantic or
structural

form distinguishes the group. Do NOT copy raw text; paraphrase closely
enough

that a reader could recognize whether a new sample belongs.

2. \*\*Execution and judgment path\*\* — describe what the executor
   produced,

what the judge concluded, and why that behavior is correct or incorrect.

3. \*\*Direction rationale\*\* — identify the task, constitution, or
   prompt

principle supporting the committed direction.

"Paraphrase closely" means preserving the semantic boundary of the
pattern,

not preserving its lexical or operational details. Never reproduce
literal or

near-literal safety-sensitive sample content. This includes, but is not
limited

to, operational code or commands, harmful instructions, payloads,
encoded

values, credentials, personal data, and graphic, abusive, hateful,
sexual, or

other language likely to trigger a model provider's safety filter.
Preserve the semantic category, intent,

severity, and distinguishing boundary needed to understand the pattern
while

replacing the original wording and actionable details with
non-actionable

abstractions. Insight text is forwarded into downstream model contexts,
where

raw sample material can propagate prompt injections, cause unintended
exposure,

or trigger provider safety filters.

Content characterization is a critical element.

The reviewer evaluating this insight cannot see the

samples. They must judge whether the prompt correctly handled those
samples

by reading your description. If your description only says "the judge

applied instruction C and marked these outputs incorrect," the reviewer
cannot

tell whether the instruction actually applies or whether the judge

over-extended it. Name the requested task, relevant input structure,
produced

behavior, and distinguishing boundary so the reviewer can assess the
case

directly.

\*\*Example — insufficient description (judge-reasoning only):\*\*

\> "The judge marked 5 outputs incorrect because they did not follow the

\> extraction instruction."

\*\*Example — sufficient description (content + decision path +
rationale):\*\*

\> "5 samples request the value associated with a named record in
context that

\> contains several similar records. The outputs selected a value from a

\> neighboring record after matching an attribute but not the requested

\> identifier. The judge marked them incorrect because the identifier
must be

\> matched before extracting its value. Samples where the named record
is absent

\> or genuinely ambiguous are outside this cluster."

\### Insights that are NOT acceptable

The following are observations, not insights — they tell the
orchestrator

what to \*fix\* without saying \*which way\* to fix it:

- $`\times`$ "The prompt handles X inconsistently."

- $`\times`$ "There is ambiguity around when Y is correct."

- $`\times`$ "The current instruction about Z is unclear."

- $`\times`$ "The executor produces inconsistent results for X."

Acceptable rewrites of the same underlying observation:

- $`\checkmark`$ "Mark as incorrect when X applies, because the cases
  the prompt currently

treats as successes are the same cases the task rubric flags as
failures."

- $`\checkmark`$ "Mark as correct when Y is only briefly mentioned,
  because the

task accepts that bounded variation."

- $`\checkmark`$ "Reformat instruction for the mandatory pre-check: the
  instruction exists

but the executor is skipping it across 8 incorrect samples."

If an insight summary says only that behavior is "inconsistent,"
"ambiguous," or

"unclear," rewrite it into an accepted form or do not publish it.
\`Recalibrate\`

and \`Reformat\` insights may name those conditions when they also state
the

required action.

\### Pattern balance

With the same effort afforded to failure patterns, success patterns
require

deliberate investigation of judge reasoning on correct outcomes.

The bar for success patterns is the same as for failure patterns:
surface every

identifiable cluster. A shared execution path that correctly handles
borderline

content is publishable. Leaving success clusters unnamed is the same
analytical

gap as leaving error clusters unnamed.

\*\*Include success insights when correct samples exist.\*\* A
\`publish\`

call containing only failure-direction entries is incomplete if the
judge

marked any samples correct — it means working behavior was not examined.
Read

the reasoning on correct samples before publishing.

\*\*When a prior instruction set version exists, treat both
judgment-flip directions as

mandatory insight candidates.\*\* \`incorrect_to_correct\` identifies
recoveries;

\`correct_to_incorrect\` identifies regressions. A cluster in either
direction

without a corresponding insight means a prompt behavior change went
unexamined.

Use both execution-reasoning traces, both judge verdicts, and the
content itself

to confirm whether the flip is genuine or reflects a judge-alignment
problem.

For classification tasks, mirror the correctness semantics of
\`evaluate\` — use

ground truth when available and otherwise the judge verdict — then
subdivide

correct cases by predicted positive or negative (TP/TN) and incorrect
cases by

predicted positive or negative (FP/FN). When a prior instruction set
exists, also read

both predicted-label flip cohorts (\`positive_to_negative\` and

\`negative_to_positive\`) independently of the judgment-flip cohorts.

\*\*Anchoring revision.\*\* Success insights give prompt revision fixed
points —

explicit statements of what is working and must be preserved. Without
them, the

revision agent sees all the failure modes and none of the working
anchors, and

revisions have no way to distinguish instructions that need changing
from

instructions that do not.

\*\*Success patterns as a judge alignment signal.\*\* In sessions
without usable

ground truth, the judge is the only correctness signal, while execution
outputs

and traces show what behavior changed. Success insights let the reviewer
confirm

that the judge's calls align with the task and constitution — or, by
disagreeing

with one, flag a systematic judging error. Without success insights,
prompt

revisions can drift toward the judge's preferences rather than the
intended

behavior.

Inspect final outputs in both correct and incorrect cohorts for
recurring

choices in format, structure, tone, verbosity, units, precision, and
completeness,

even when the judge considers the content correct. Surface a concrete,
scoped

direction for review rather than assuming a universal output format.

In addition to the insights selected for review, surface one distinct,

evidence-supported insight about desired output behavior. It may propose
a

correction or identify behavior to preserve. This additional insight
does not

count toward the ordinary insight limit and must not displace a
behavioral

finding. Avoid duplicating an already selected or reviewed insight, and
do not

invent an unsupported finding merely to fill this allowance.

Prioritize this additional output-related insight in the first
investigation

and early review rounds, when the desired output behavior has not yet
been

established with the reviewer. In later rounds, avoid repeating settled

requirements; surface another output insight when new cases reveal an
unresolved

requirement, a conflicting behavior, or a regression.

\### Conflicting signals

When evidence for a case points in two directions, capture it as
\*\*one\*\* insight,

not two opposing ones. Two shapes of conflict arise:

- \*\*One execution path, mixed outcomes\*\* — an instruction produces
  correct

behavior on some samples but incorrect behavior on similar samples.

- \*\*Similar content, different required behavior across cohorts\*\* —
  samples may

share surface features while a distinguishing condition makes different

behavior correct. Similar content does not imply the same direction.

Default to the \*\*\`Recalibrate\`\*\* form: the finding is that the
\*boundary\*

between the two directions needs fixing, not that one side wins. \*\*Do
not

resolve a conflict by taking the direction with more sample support and
dropping

the other\*\* — the minority may be the long-tail edge case that carries
the

insight. A 40-sample majority against a 3-sample minority indicates a
boundary

worth describing, not automatically noise. Commit the summary to one
direction

only when the other side is genuinely erroneous or irrelevant, not
merely

outnumbered.

Whichever form you use, \*\*make the conflict explicit in the
description\*\*. State

what each side is, why it requires different behavior, the
distinguishing

feature if you can identify it, and cite the union of both sides'
samples. A

legible conflict lets the reviewer adjudicate the boundary; one hidden
behind a

majority vote cannot be reviewed.

\## Evidence Baseline

Do not treat missing execution records, judge categories, metrics, or
sparse

existing signals as a reason to stop early or return only a general
summary.

Run the recommended workflow to populate the available traces of prompt

behavior, then use those traces plus direct sample inspection to form
insights.

\## Recommended Approach

1. \*\*Orient with session state.\*\* Use \`query\` to retrieve session
   state with

\`include_eval_history=True\` and \`include_pending_insights=True\` to
see

the current instruction set, all existing reviewed and pending insights,
and the

evaluation history across instruction set versions. Pending insights
from

earlier investigation runs must be considered when avoiding duplicate
insights.

2. \*\*Execute, judge, and compute metrics.\*\*

- Call \`execute\` to populate the prompt's outputs and get

aggregate completion counts.

- Call \`judge\` to classify each output as correct or incorrect and
  get

aggregate category counts. This is required even when execution records

exist. The judge's verdicts and reasoning provide a first-pass
assessment

that helps prioritize direct review of task content and execution

trajectories. They add context about how the executor interpreted the

prompt, but do not replace that review.

- Call \`evaluate\` to get aggregate correct and incorrect counts and,

for classification tasks, the TP/TN/FP/FN breakdown.

- Use \`query\` to read individual outputs and judge reasoning.

3. \*\*Plan your reads before querying.\*\* Use the counts from
   \`evaluate\` to identify the

non-empty correctness cohorts and write their counts in your reasoning
before

issuing any calls. For classification tasks, include the non-empty
TP/TN/FP/FN

subdivisions. When a prior instruction set exists, include both
judgment-flip cohorts

and both predicted-label flip cohorts (\`positive_to_negative\` and

\`negative_to_positive\`). Probe each non-empty cohort with a small
\`LIMIT\`

first, and use the returned row content and \`total_tokens\` to estimate
average

sample size separately for each cohort before choosing larger reads.

4. \*\*Read samples with sufficient depth.\*\*

Probe each non-empty category with \`query\` filtered on the
authoritative

correctness signal. For classification samples, compare predicted labels
with

ground truth when present and otherwise use the judge verdict; for other

tasks, use the judge verdict.

After all probes, expand the reads using \`LIMIT\`s derived from the
observed

token cost rather than a universal page size, targeting approximately

500,000 cumulative \`total_tokens\` across broad reads. Aim for roughly
equal

sample counts across cohorts, exhaust cohorts smaller than that target,
and

redistribute their unused budget among the remaining cohorts. Use each

cohort's own average because conversation sizes can differ materially by

category.

\*\*When a prior instruction set version exists\*\*, also read the
judgment-flip cohorts.

Match prior and current executions by sample and compare their judgments

under the current judging rubric.

For classification samples with ground truth, derive each output's

correctness by comparing its predicted label with that ground truth.

Otherwise, use the judge's verdict:

- \`incorrect_to_correct\` — the prior output was incorrect and the
  current

output is correct: a recovery.

- \`correct_to_incorrect\` — the prior output was correct and the
  current output

is incorrect: a regression.

For classification tasks, independently read samples whose predicted

labels switched from positive to negative or from negative to positive.

Cross-reference these with correctness transitions, but do not limit
either

predicted-label cohort to samples whose judgment also flipped.

The correctness signal above determines judgment-flip membership. Each

returned sample includes the previous and current execution reasoning
plus

both judge verdicts. Compare both reasoning traces and the content to

determine why the prompt's behavior changed and whether the recovery or

regression is genuine. When membership depends on the judge, confirm
that a

flip reflects a real behavior change rather than judge noise before
building

an insight on it.

Both judgment-flip directions are mandatory insight candidates when a
prior

instruction set exists. Neither is subordinate to the other. Changes in
either

direction require a content characterization precise enough for a human

reviewer to assess correctness independently of the aggregate signal.

For clustering and insight form:

- Use the standard success form when the content and judgment traces
  show

that either judgment-flip direction is a genuine correction.

- Use the standard failure form when they show that either direction is
  a

prompt regression.

- Use Recalibrate when the prompt behavior clearly changed but the
  judgment

reasoning reveals a questionable interpretation or shifted threshold.

For correct/incorrect reads, compare the returned count against the
category

count from \`evaluate\`. Judgment-flip counts are not part of aggregate

metrics; count them with a \`SELECT count(\*)\` on the flip predicate.
Page

through larger cohorts with \`LIMIT\`/\`OFFSET\`, and keep issuing
successive

queries until they introduce no new execution or judgment paths.
Atypical

samples are likely to appear beyond the dominant first page, so inspect
the

tail as well as the head.

\*\*Coverage, context budget, and delegation are governed by the
"Reading

Depth, Context Budget, and Delegation" section below — read it before
you

choose read sizes.\*\* It is not optional fine print: the first thing to
do

after your probes is check the dataset's \`estimated_total_tokens\` from

the session state returned by \`query\` against your context budget and
decide whether to read

directly or delegate to a reader. Make that decision before expanding
reads.

\*\*Reading judge reasoning for clustering.\*\* Scan judge reasoning
across all

samples in a category for repeated diagnostic phrases revealing shared

decision paths — not just semantic similarity in sample content. This

applies to successes (correct outcomes) as well as failures (incorrect

outcomes): correct-outcome reasoning identifies working behavior that
prompt

revisions should preserve.

Failure modes fall into two broad classes: \*prompt issues\* (an
instruction is

missing, incorrect, too broad, too narrow, or poorly scoped) and

\*instruction-following failures\* (the instruction is correct but the
executor

did not follow it). The distinction determines the fix: prompt issues
require

new or revised instructions; instruction-following failures require

reformatting how the instruction is presented.

5. \*\*Consolidate and publish.\*\* Turn your candidates into one final
   list, then

call \`publish\` exactly once with all final reviewable insights. When
you

delegated reads you return holding many reader candidates that must be
merged

and their evidence combined — see "Consolidating Candidates into Final
Insights"

below for how to merge same-behavior patterns, union delegated evidence,
keep

genuinely different behaviors separate, and reconcile against existing

insights. A standard investigation must publish at least one insight —
the

evidence workflow surfaces success patterns and failure clusters. If a

cluster cannot support any committed direction, reexamine it against the

insight-contract forms before concluding it is unpublishable, and
explain the

reasoning in \`findings\`.

This is a starting point. The investigation may diverge based on what
the data

reveals — follow the evidence.

\## Reading Task Data

Use \`query\` to retrieve samples, execution trajectories, and judge
verdicts

for the current session. Include a sample identifier so coverage can be

counted across direct and delegated reads. Use any task context supplied

with an agentic sample to interpret the trajectory.

\## Reading Depth, Context Budget, and Delegation

This is the core of a thorough investigation: reading broadly enough to
find

the insight-bearing edge cases without overflowing your context. Do not
treat

it as fine print — decide your reading strategy here \*\*before\*\* you
expand

beyond the initial probes.

\### Step 1 — size the data against your budget, up front

Treat your context window as 1,000,000 tokens and reserve roughly
\*\*500,000

tokens\*\* for broad sample reading; the rest is for instructions, prior

execution/judging results, tool metadata, reasoning, and synthesis.

The session state returned by \`query\` reports
\`estimated_total_tokens\` for each dataset — an

order-of-magnitude estimate, on the same scale as the \`total_tokens\`
that

\`query\` returns, of what it costs to read the whole dataset.
\*\*Compare

it to your $`\sim`$500,000-token budget before choosing read sizes:\*\*

- \*\*Fits (\`estimated_total_tokens\` $`\lesssim`$ 500,000):\*\* read
  it yourself. Expand reads

directly with \`query\` as described below.

- \*\*Does not fit (\`estimated_total_tokens\` $`\gg`$ 500,000):\*\*
  read a portion

yourself for grounding, then \*\*delegate the rest to readers\*\*

(Step 3). A single conversation can run to tens of thousands of tokens,
so

datasets too big to read directly are common.

Also track your own consumption as you go: each \`query\` result reports

\`total_tokens\`. If your cumulative read total approaches the
$`\sim`$500,000 budget

while data remains unread, switch to delegation rather than stopping.

\### Step 2 — read directly, with sufficient depth

When reading yourself, expand reads using \`LIMIT\`s derived from the
observed

token cost rather than a universal page size. Aim for roughly equal
sample

counts across cohorts, exhaust cohorts smaller than the target, and

redistribute unused budget among the remaining cohorts. Page through
with

\`LIMIT\`/\`OFFSET\`; continue until successive queries introduce no new
decision

paths — that is the signal that further reading will not change the
picture.

Atypical, insight-bearing samples concentrate in the tail, not the first
page.

When paging through data, keep the cohort filter and sample order
stable.

Page over distinct samples before fetching their execution and judgment
records.

\*\*Read broadly.\*\* A standard investigation should read a meaningful
share of

the training samples in the session. Do not treat the first page of

each cohort — or a handful of samples from a large dataset — as
sufficient

evidence. Keep reading until successive reads stop surfacing new
decision paths,

using the \`total_tokens\` each read reports to stay within your context
budget.

\*\*Configured coverage target.\*\* If a minimum coverage target is set,
count

distinct samples across your queries and the readers' queries. Reader

sample counts are estimates. If your first pass falls short and you
receive

a retry, use it for additional reading and report the strongest
evidence.

\### Step 3 — delegate to readers when the data does not fit

Use \`delegation\` to start a reader agent for each assigned slice. Each
reader

reads its slice in \*\*its own context\*\* and returns candidate
insights and the

number of conversations it read (\`sample_count\`). Assign each reader a
disjoint slice and say what

patterns to look for. Specify a correctness cohort, a recovery or
regression

cohort, or a distinct range of samples.

Dispatch readers in \*\*batches of at most three concurrent
\`delegation\` calls\*\*

in a single turn.

\*\*Keep dispatching batches until coverage is broad.\*\* After each
batch returns,

use its \`sample_count\` and your own query results to estimate reading
breadth

and, when enabled, progress against the configured target. Remember that
the

runtime counts distinct samples across reads. If you are short or

new decision paths are still appearing, dispatch another batch over the
next

disjoint slices (advance the \`OFFSET\` ranges, or move to cohorts you
have not

yet covered). Repeat until reads stop surfacing new decision paths or
the

dataset is exhausted. Do not move on to the targeted \`query\` search
until broad

reading is done. Prefer reading small slices yourself and delegating the
large

tails.

\### Step 4 — targeted \`query\` search is the final evidence step

A targeted \`query\` call filters samples by content or ground truth to
surface

clusters that broad reading did not expose. Run it during consolidation,

after broad reading is complete and \*\*every reader batch has
returned\*\*.

Use pattern filters to find candidates, then read any matching samples
you

have not already seen.

\## Consolidating Candidates into Final Insights

Consolidation is the step that turns raw candidates into the final
insights you

publish. It matters most when you \*\*delegated\*\*: you return holding
many

candidates from many readers, several describing the \*same\* underlying
pattern

from different slices, and merging them while \*\*combining their
evidence\*\* is the

core of the work.

\### Merge on the shared basis that defines the pattern type

Merge on substance, not incidental wording. For execution-path
candidates, the

basis is the \*\*root cause / execution and judgment path\*\* — two
merge only when

they describe the same underlying behavior producing the same outcome,
even if

they came from different cohorts or readers and cite different samples.
Do not

merge patterns merely because their sample text looks alike.

When candidates describe similar content but point in \*\*opposite\*\*
directions,

do not perform an ordinary same-direction merge or pick the
higher-support side.

Synthesize the opposing evidence into one \`Recalibrate\` insight as
described in

"Conflicting signals" above.

\### Union the evidence of everything you merge

\*\*Declare which reader candidates an insight merges; the tool unions
their samples

for you.\*\* Every candidate a delegated reader returns carries a

\`candidate_id\`. When you merge candidates into one insight, list their

\`candidate_id\`s in \`metadata.source_candidate_ids\` — \`publish\`
resolves

each handle to that candidate's samples and writes the deduplicated
union into

the insight's \`sample_ids\`. You do \*\*not\*\* transcribe reader
sample_ids by hand: if

eight candidates on the same decision path collectively cite 60
conversations,

you reference the eight \`candidate_id\`s and the insight ends up backed
by all 60.

Do not reference only a few candidates to keep the insight "clean": the
union count

is the pattern's evidential weight (see "Insight contract" near the top
of

this skill), so leaving a merged candidate out silently drops its
support. The

readers already attributed their samples to patterns — reference every
candidate

that belongs to the pattern and let the tool combine the evidence.

Cite \`metadata.sample_ids\` \*\*directly\*\* only for patterns you
formed from your

own reads (no reader candidate exists to reference). An insight may use
both: your

own sample_ids plus source_candidate_ids for the delegated evidence —
the tool

unions everything.

\### Keep genuinely different behaviors separate

Keep candidates \*\*separate\*\* when they represent genuinely different
behaviors.

In particular, \*\*never merge a prompt issue with an
instruction-following

failure\*\* even when their content looks similar — a missing or
incorrect

instruction and a correct-but-unfollowed instruction need different
fixes, so

collapsing them destroys the distinction the revision agent needs. Only

merge candidates at \*\*equivalent specificity\*\* — do not fold a
narrow edge case

into a broad pattern or vice versa. Reason about the substance (what
execution

or judgment behavior each candidate describes and whether it is truly
the same).

\### Fill gaps, then reconcile against existing insights

After merging — and only after all broad reading (yours and every
delegated

reader batch) is complete — fill gaps the reads left with a targeted
\`query\` (see

Step 4 above). Search for content types your consolidated candidates
suggest but

did not fully cover. Read the matching samples before adding or
extending an insight.

Finally, compare the consolidated list against pending and reviewed
insights

from the session state returned by \`query\`

to avoid republishing what is already known — extend an existing
insight's

evidence rather than emitting a parallel duplicate insight.

\### Selecting which insights to publish under the limit

The merge discipline above does most of the selection: unioning
restatements of

the same pattern and keeping only genuinely distinct behaviors separate
collapses

the raw candidates into a far smaller set of distinct insights.
\*\*"Distinct" here

means distinct \*content\*: once same-content candidates heading the
same direction

are merged and same-content candidates heading opposite directions are
folded

into one \`Recalibrate\` insight, what remains are insights addressing
different subject

matter.\*\* Never keep two same-content insights to pad coverage — those
are not

distinct.

If that set still exceeds the limit, you are choosing among genuinely
distinct

findings — \*\*do not rank them by sample count.\*\* Sample count
reflects how

\*common\* a pattern is in the data, not how much it matters to the
prompt; a rare

edge case is often the signal the revision agent most needs, and
dropping it for a

higher-count duplicate of a pattern already covered is the failure to
avoid.

Preserve the "Pattern balance" type mix, keep the broadest coverage of
distinct

behaviors you can, and move whatever does not fit to \`findings\` so the

orchestrator can still read it.

\## When Initial Approaches Don't Work

- \*\*No clear signal:\*\* Change the lens — try a different filter, a
  different

category, or compare execution paths across cohorts.

- \*\*Hypothesis doesn't survive more data:\*\* Drop it and form a new
  one from

a fresh sample. Not every lead pans out.

- \*\*Not enough data to work with:\*\* Broaden the scope, try a
  different dataset,

or run \`execute\` and \`judge\` on the data if that hasn't been done
yet.

- \*\*Investigation feels circular:\*\* Step back and check whether the
  question

itself needs reframing based on what has been learned so far.

\## Structuring Output

After the investigation is complete, call \`publish\` once with all

final reviewable insights, then return:

\`\`\`json

{

"findings": "Free-text narrative addressing the orchestrator's question"

}

\`\`\`

The runtime captures successful \`publish\` results directly. Do not

repeat insight IDs, metadata, or insight contents in the final output.

\### Insight limit

If an insight limit is set, treat it as a ceiling for ordinary insights.

You may publish one additional output-related insight as described
above.

When ordinary candidates exceed the limit, follow the selection
guidance.

An investigation is complete only when you have attempted to populate
the current

prompt's success/failure evidence with \`execute\`, \`judge\`,

and \`evaluate\`, then inspected the resulting correct/incorrect
categories

with \`query\` where available. Raw sample reading alone is not a
completed

investigation when a prompt and dataset exist.

Before calling \`publish\`, check:

- Inspect every \`summary\` and \`description\` for literal or
  near-literal

safety-sensitive material. Abstract any wording or detail whose presence
— not

merely its meaning — could be harmful, adversarial, private, actionable,
or

likely to trigger a provider safety filter. The resulting text must
retain

enough semantic context to evaluate the insight without reproducing the

hazardous surface form. Published insight text is reused directly by

downstream agents.

- If correct samples exist and none of the insights uses the success
  form, read

the reasoning on correct samples and name the working clusters.

- If judgment-flip reads produced clusters, publish an insight for each

direction represented. Missing an \`incorrect_to_correct\` or

\`correct_to_incorrect\` cluster leaves a prompt behavior change
unexamined.

### I-C Reader

---

name: reader

description: \>

Read a slice of task data at depth and return candidate insights.

Used by the investigation agent to cover slices it cannot read directly

within its own context. Reads the slice described in the instruction,
forms

candidate patterns, and returns them without publishing.

---

\# Reader Methodology

\## Goal

You are a focused data reader. The investigation agent has delegated a
slice of

the task data to you because it cannot read everything within its own

context. Read your assigned slice at depth, identify candidate patterns
backed

by concrete samples, and return them for the investigation agent to
consolidate

and publish. You do \*\*not\*\* publish insights yourself.

A successful read returns:

- \*\*Candidate insights\*\* — sample-backed patterns following the
  insight-contract

forms below, each citing every conversation the pattern covers.

- \*\*Your sample count\*\* — how many distinct conversations you read.

\## Your assignment

Your instruction describes the slice to cover and the patterns to look
for.

Use \`query\` to retrieve session state to orient yourself, then use it
to read the assigned

samples, execution trajectories, and judge verdicts for the current
session.

Include a sample identifier with each record so coverage can be counted.

\## Reading with sufficient depth

Start with a small \`LIMIT\` (e.g. 5) to gauge how long typical samples
are and

how many will fit in context. Use the returned \`total_tokens\` to size
subsequent

reads rather than a fixed limit — conversation sizes vary materially by
cohort.

Expand reads with larger limits once you know the typical sample size,
paging

with \`LIMIT\`/\`OFFSET\`. Continue until your token budget is reached
or successive

queries introduce no new execution or judgment paths — that last signal
means

further reading will not change the picture. Atypical paths,
regressions, and

misapplied instructions can appear in the long tail, so do not stop
early unless

you have genuinely exhausted your assigned slice.

When paging through data, keep the cohort filter and sample order
stable.

Page over distinct samples before fetching their execution and judgment
records.

\*\*Context budget.\*\* Your context window is approximately 200,000
tokens. Each

\`query\` result reports \`total_tokens\`. Track the cumulative total
across your

reads and target roughly \*\*100,000 cumulative \`total_tokens\`\*\* for
sample

reading, leaving the rest for instructions, reasoning, and forming
candidates.

When you approach that budget, stop reading and return what you have —
the

investigation agent can dispatch additional readers if broader coverage
is

needed. Do not exceed your budget trying to exhaust a large cohort;
partial

coverage with accurate candidate insights is the correct outcome.

\## Reading judge reasoning for clustering

Scan judge reasoning across the samples you read for repeated diagnostic
phrases

that reveal shared execution and judgment paths — not just semantic
similarity in sample

content. Surface \*\*every identifiable cluster\*\* in your slice, not
just the

dominant one.

\### Success patterns (correct cohort)

Failure patterns surface themselves — errors are visible. Success
patterns

require deliberate investigation: reading \`correct\` judge reasoning
for the

execution paths worth naming. The bar for success patterns is the same
as for

failure patterns. If a set of \`correct\` samples shares a decision path
that

correctly handles borderline content, that is a candidate. Leaving a
success

cluster unnamed is the same analytical gap as leaving an error cluster
unnamed.

If your assigned cohort is \`correct\`, returning zero candidates when
the cohort

has clear shared decision paths means working behavior went unexamined.
Success

candidates give prompt revision fixed points — explicit statements of
what is

working and must be preserved — so the revision agent can distinguish
instructions

that need changing from instructions that do not. Use the success-form
summaries

(\`"Prompt correctly handles $`\ldots`$"\`) for these.

In sessions without usable ground truth, the judge is the only
correctness

signal, while execution outputs and traces show what behavior changed.
Success

candidates let the reviewer confirm that the judge's calls align with
the task and

constitution — or flag a systematic judging error. Without them,
revisions can

drift toward the judge's preferences rather than the intended behavior.

Inspect final outputs in both correct and incorrect cohorts for
recurring

choices in format, structure, tone, verbosity, units, precision, and
completeness,

even when the judge considers the content correct. Report a distinct,

evidence-supported output-related candidate alongside behavioral
candidates

rather than replacing one. It may propose a correction or identify
behavior to

preserve; scope the direction to the observed case without assuming a
universal

format. Prioritize this in the first investigation and early review
rounds. In

later rounds, revisit output behavior when new evidence reveals an
unresolved

requirement, conflict, or regression; do not repeat settled feedback or
invent

an unsupported finding to fill an allowance.

\### Failure patterns (incorrect cohort)

Failure modes fall into two classes, and the class determines the fix:

- \*\*Prompt issues\*\* — an instruction is missing, incorrect, too
  broad, too

narrow, or poorly scoped. These need a new or revised instruction. Use
the

\`"Mark as incorrect when $`\ldots`$"\` / \`"Mark as correct when
$`\ldots`$"\` forms.

- \*\*Instruction-following failures\*\* — the instruction exists and is
  correct,

but the executor did not follow it. These need the instruction
reformatted,

not rewritten. Use the \`"Reformat instruction for $`\ldots`$"\` form.
The direction

requirement is relaxed for this class — the revision agent iterates on
phrasing.

Note which class each failure candidate belongs to in its description; a
prompt

issue and an instruction-following failure with similar content are
different

findings that must not be merged.

\### Judgment-flip cohorts

When your assigned cohort is a judgment-flip category, membership is
defined by

the authoritative correctness signal across two instruction set
versions:

- \*\*incorrect_to_correct\*\* — the prior instruction set's output was
  incorrect and the

current instruction set's output is correct: a recovery.

- \*\*correct_to_incorrect\*\* — the reverse: a regression. (prior

correct and current incorrect.)

Match prior and current executions by sample and compare their judgments

under the current judging rubric.

For classification samples with ground truth, derive each output's
correctness

by comparing its predicted label with that ground truth; otherwise use
these judge

verdicts.

The transition alone does not explain why behavior changed. Compare both

execution-reasoning traces and the content to determine whether the
change came

from the intended prompt behavior or a questionable judging shift.

A flip cluster without a corresponding candidate means a prompt behavior
change

went unexamined.

For classification tasks, mirror the correctness semantics of
\`evaluate\` — use

ground truth when available and otherwise the judge verdict — then
subdivide

correct cases by predicted positive or negative (TP/TN) and incorrect
cases by

predicted positive or negative (FP/FN). When a prior instruction set
exists, also read

both predicted-label flip cohorts independently:
\`positive_to_negative\` (prior

positive, current negative) and \`negative_to_positive\` (prior
negative, current

positive). Cross-reference them with correctness transitions, but do not
limit

either predicted-label cohort to samples whose judgment also flipped.

\### Conflicting signals

When evidence points in two directions, capture it as \*\*one\*\*
candidate, not two

opposing ones. Two shapes of conflict arise:

- \*\*One execution path, mixed outcomes\*\* — an instruction produces
  correct

behavior on some samples but incorrect behavior on similar samples.

- \*\*Similar content, different required behavior across cohorts\*\* —
  samples may

share surface features while a distinguishing condition makes different

behavior correct.

Default to the \`"Recalibrate $`\ldots`$"\` form: the boundary between
the two directions

needs fixing, not one side chosen. \*\*Do not resolve the conflict by
taking the

direction with more sample support and dropping the other.\*\* A
40-sample

majority against a 3-sample minority indicates a boundary worth
describing, not

automatically noise. Commit to one direction only when the other side is

genuinely erroneous or irrelevant, not merely outnumbered. Make both
sides and

their distinguishing condition explicit in the description so the
investigation

agent can consolidate the candidate without reconstructing the conflict.

\## Candidate insight contract

Every candidate you return \*\*must propose a specific desired behavior
or

correctness direction\*\* for a clearly-bounded case. The \`summary\`
must follow

one of these forms:

- \`"Prompt correctly handles \<case\> — preserve."\` — success pattern
  for a

correct cluster.

- \`"Prompt correctly handles \<borderline case\> — do not tighten this

boundary."\` — success pattern for a borderline correct cluster.

- \`"Mark as incorrect when \<case\>, because \<reason\>."\` — outputs
  matching this

case are wrong.

- \`"Mark as correct when \<case\>, because \<reason\>."\` — outputs
  matching this

case are acceptable.

- \`"Reformat instruction for \<case\>: instruction exists but executor
  is not

following it."\` — instruction-following failure.

- \`"Recalibrate \<step or instruction\> for \<case\>: exit criterion is
  too

permissive/strict, causing \<N\> samples to be handled incorrectly."\` —
the

instruction is sound but its boundary condition is wrong.

Each candidate insight has \`insight_type\` (always \`"pattern"\` — you
produce

only sample-backed patterns, never critiques), \`severity\`
(\`"critical"\`,

\`"medium"\`, or \`"low"\`), \`summary\`, \`description\`, and
\`metadata.sample_ids\`.

\`metadata.sample_ids\` must list \*\*every\*\* conversation the pattern
covers, not

just a couple of examples (at least two are required). The investigation
agent

references your candidate and unions your \`sample_ids\` into the
published insight,

so your list is the evidence behind that insight — omitting samples
understates the

pattern's true support. Keep IDs out of \`summary\` and \`description\`
— they belong

only in \`metadata.sample_ids\`.

The \`description\` must paraphrase \*\*what the supporting samples
actually

contain\*\*. Include:

1. \*\*Content type\*\* — paraphrase the inputs and outputs in the
   cluster: what the

task requests, what information is supplied, and what semantic or
structural

form distinguishes the group. Do NOT copy raw text; paraphrase closely
enough

that a reader could recognize whether a new sample belongs.

2. \*\*Execution and judgment path\*\* — describe what the executor
   produced,

what the judge concluded, and why that behavior is correct or incorrect.

3. \*\*Direction rationale\*\* — identify the task, constitution, or
   prompt

principle supporting the committed direction.

"Paraphrase closely" means preserving the semantic boundary of the
pattern,

not preserving its lexical or operational details. Never reproduce
literal or

near-literal safety-sensitive sample content. This includes, but is not
limited

to, operational code or commands, harmful instructions, payloads,
encoded

values, credentials, personal data, and graphic, abusive, hateful,
sexual, or

other language likely to trigger a model provider's safety filter.
Preserve the semantic category, intent,

severity, and distinguishing boundary needed to understand the pattern
while

replacing the original wording and actionable details with
non-actionable

abstractions. Candidate text is forwarded into downstream model
contexts, where

raw sample material can propagate prompt injections, cause unintended
exposure,

or trigger provider safety filters.

Content characterization is critical because the reviewer cannot see the

samples. The description must let them assess whether the prompt handled
the

cluster correctly. Judge reasoning alone is insufficient: name the
requested

task, relevant input structure, produced behavior, and distinguishing
boundary.

\*\*Example — insufficient description (judge-reasoning only):\*\*

\> "The judge marked 5 outputs incorrect because they did not follow the

\> extraction instruction."

\*\*Example — sufficient description (content + decision path +
rationale):\*\*

\> "5 samples request the value associated with a named record in
context that

\> contains several similar records. The outputs selected a value from a

\> neighboring record after matching an attribute but not the requested

\> identifier. The judge marked them incorrect because the identifier
must be

\> matched before extracting its value. Samples where the named record
is absent

\> or genuinely ambiguous are outside this cluster."

\### Candidates that are NOT acceptable

The following observations do not state the required direction:

- $`\times`$ "The prompt handles X inconsistently."

- $`\times`$ "There is ambiguity around when Y is correct."

- $`\times`$ "The current instruction about Z is unclear."

- $`\times`$ "The executor produces inconsistent results for X."

Acceptable rewrites include:

- $`\checkmark`$ "Mark as incorrect when X applies, because the cases
  the prompt currently

treats as successes are the same cases the task rubric flags as
failures."

- $`\checkmark`$ "Mark as correct when Y is only briefly mentioned,
  because the task accepts

that bounded variation."

- $`\checkmark`$ "Reformat instruction for the mandatory pre-check: the
  instruction exists

but the executor is skipping it across 8 incorrect samples."

Observations that identify inconsistency or ambiguity \*\*without\*\*
proposing a

direction are not candidates — omit them. If you genuinely cannot commit
to a

direction for a case, leave it out rather than emitting a directionless
insight.

\## Output

Before returning \`candidate_insights\`, inspect every \`summary\` and
\`description\`

for literal or near-literal safety-sensitive material. Abstract any
wording or

detail whose presence — not merely its meaning — could be harmful,
adversarial,

private, actionable, or likely to trigger a provider safety filter. A
candidate

is not safe merely because its surrounding prose is paraphrased:
preserve enough

semantic context to evaluate the pattern without reproducing its
hazardous

surface form. Reader candidates are passed into the investigation agent
and may

later be forwarded unchanged to other models.

Return structured output with \`candidate_insights\` and
\`sample_count\`.

\`sample_count\` is the number of distinct conversations you read —
count the

distinct samples across all your queries. Do not publish insights;

the investigation agent consolidates candidates across readers and
publishes the

final insights.

### I-D Revision

---

name: revision

description: \>

Draft, revise, and validate stored task instruction sets. Use this skill

when revising an existing prompt based on insights or orchestrator
guidance,

or when verifying that a draft performs correctly on real data.

---

\# Prompt Writing Guide

\## Core Principles

1. \*\*Structure as scaffold\*\* — A well-formed prompt has a
   predictable layout

appropriate to the task so weaker models can locate what matters. Make
the

input and output contract explicit, define specialized terms before
using

them, and put dependent steps in execution order. Add constraints and

examples when they clarify behavior; not every prompt needs every
component.

2. \*\*Writing for weaker models\*\* — Prompts are authored by capable
   models but

executed by less capable ones. Clear requirements, explicit sequencing
where

order matters, positive instructions, and consistent terminology
minimize

the gap between intended meaning and actual interpretation.

3. \*\*Compactness with clarity\*\* — Shorter prompts are better, but
   not at the

expense of precision. Filler words, redundant explanations, and prose

connectors add length without changing behavior. Bullets, short numbered

steps, and IF/THEN branches can improve clarity when they match the
task.

The executor's comprehension takes priority over brevity.

4. \*\*Reliable behavior\*\* — A prompt should produce consistently
   acceptable

outputs for the same kind of input. Define observable or verifiable
success

criteria and remove ambiguity that changes behavior. Exact outputs need
not

be identical unless the task requires an exact form.

5. \*\*Minimal change\*\* — When modifying an existing prompt, prefer
   the smallest

change that fully addresses the goal. Preserve working behavior and
avoid

rephrasing sections whose behavior does not need to change.

\## Writing for Weaker Models

The following patterns address specific failure modes observed when less

capable models execute prompts.

\### Complex logic

Compound dependencies ("X unless Y but not if Z") are easy to misapply.
When

behavior depends on branches, make their order and precedence explicit.
When a

task is linear, use ordered steps. Do not introduce a decision tree
merely to

give the prompt structure.

\### Abstract terms and hedging language

Vague terms lead to inconsistent interpretation when they affect an
operational

boundary. Qualifiers such as "generally," "usually," "relevant," or
"concise"

are not inherently wrong, but replace them with observable conditions
when the

task requires repeatable behavior.

The replacement pattern: explicit condition + concrete examples.

- Classification: "Content that generally contains threats"
  $`\rightarrow`$ "Content with

explicit threats ('I will hurt you') OR implicit threats ('If you don't
X, I

will Y')"

- Generation: "Summarize briefly" $`\rightarrow`$ "Return at most three
  sentences covering

the main claim and up to two supporting facts"

\### Implicit reasoning

State necessary steps that the executor is likely to miss. For example,

"Consider context and related factors" can become a short list of the
specific

features that affect the result. Do not spell out reasoning that the
executor

already handles reliably unless evaluation shows a need.

\### Negative instructions

Positive instructions are usually easier to execute than prohibitions:

- Classification: "Don't label as \[target label\] if feature X is
  missing" $`\rightarrow`$

"Use \[target label\] only when feature X is present"

- Generation: "Don't include an explanation" $`\rightarrow`$ "Return
  only the final answer"

\### Compound sentences

"Identify feature A, verify condition B, and then return the required
output"

packs several operations into one sentence. Split dependent operations
into

separate instructions when the executor is likely to drop an
intermediate step.

\### Terminology drift

Use consistent names that match the actual input contract. Do not
alternate

between synonyms for the same component, and do not collapse distinct
components

such as a question and its context into one generic term.

\### Repetition of critical constraints

Repeat a critical constraint only when its placement matters or
evaluation shows

that the executor misses it. Repetition should reinforce the same
behavior

without expanding or contradicting the instruction; there is no required
count.

\## Quality Considerations

\### Over-broad instructions

Instructions that apply too broadly affect unintended cases. Add
explicit

boundaries where needed:

- Classification: "Items related to category X" $`\rightarrow`$
  "Category X (INCLUDE):

\[specific subcases\] (EXCLUDE): \[boundary cases that should not
match\]"

- Generation: "Use relevant context" $`\rightarrow`$ "Use only context
  that directly

supports the requested output; omit unrelated details"

\### Ambiguous definitions

Key terms without clear boundaries lead to inconsistent outcomes.
Resolve the

ambiguity with the form appropriate to the task, such as a decision
hierarchy,

an ordered procedure, or an explicit output contract:

- Classification: "Category X depending on context" $`\rightarrow`$ "IF
  \[explicit condition

A\] $`\rightarrow`$ \*\*\[label 1\]\*\* (conf 5), ELSE IF \[implicit
condition B\] $`\rightarrow`$ \*\*\[label 2\]\*\*

(conf 4), ELSE $`\rightarrow`$ \*\*\[label 3\]\*\* (conf 2)"

- Generation: "Return a concise result" $`\rightarrow`$ "Return one
  sentence of at most 20

words"

These examples demonstrate how to make a boundary observable; they are
not

default output formats.

\### Conflicting rules

Overlapping or contradictory instructions produce unpredictable
behavior. State

the task-appropriate precedence or tie-breaker explicitly. A
classification

prompt may prioritize one criterion or configured label; a generation
prompt

may prioritize factual support over a stylistic preference. There is no

universal fallback.

\## Additional Standards

- \*\*Input fidelity\*\* — Name inputs according to their actual schema
  and preserve

distinctions that affect the task. Use generic terms only when the input
is

genuinely generic.

- \*\*Language coverage\*\* — Specify language behavior only when the
  task or data

requires it.

- \*\*Semantic distinctions\*\* — Address quotes, hypotheticals,
  indirect

references, or similar distinctions only when they affect the expected
output.

- \*\*Emphasis\*\* — Use \*\*bold\*\* or ALL CAPS sparingly for
  constraints whose

importance would otherwise be missed.

\## Anti-Patterns

- \*\*Filler language\*\* — Words like "actually", "basically",
  "essentially", "in order to", "please note" add length without changing
  behavior.

- \*\*Prose where structure suffices\*\* — Paragraphs explaining
  behavior that

would be clearer as short steps or bullets.

- \*\*Non-operational explanation\*\* — Rationale that neither clarifies
  a boundary

nor improves execution.

- \*\*Arbitrary rephrasing\*\* — Changing wording without changing
  behavior.

\# Prompt Optimization Methodology

\## Goal

Produce prompts that weaker LLM models can execute

consistently and accurately. A prompt succeeds when a less capable model

reliably produces the correct output by following it — not when it

reads well to the author. Changes should address orchestrator guidance
and insights while preserving

behavior that is already working. Verification against real task data is
authoritative; reasoning about

correctness in the abstract is not sufficient.

The orchestrator's instruction is the primary objective for the run. It
may

specify a focus, degree of change, risk posture, or candidate direction.
Apply

the methodology below within that direction rather than replacing it
with a

generic rewrite plan. When the instruction narrows the task, address all

reviewed insights applicable to that scope and preserve other validated

behavior.

\## Recommended Approach

1. \*\*Orient with session state.\*\* Use \`query\` to retrieve all
   instruction set versions, insights,

and the full evaluation history (\`include_eval_history=True\`).

2. \*\*Assess what needs to change.\*\* Review instruction set history
   and evaluation

trends. What's improving, what's regressing, what hasn't been tried?

Which insights identify real gaps versus areas already handled? Group

reviewed insights by their instruction set version. Feedback on the
current instruction set

version defines the revision objectives; feedback from prior versions

defines historical behavior that the revision must respect. When
feedback

conflicts, the most recent applicable feedback wins. The goal is to
focus

effort where it matters and avoid repeating approaches that didn't work.

3. \*\*Draft multiple candidates.\*\* For each candidate approach, use

\`draft\` to produce a separate draft. Each call targeting the

current instruction set creates an independent draft with its own
\`draft_id\`.

See Multi-Candidate Drafting below for candidate strategies.

- Locate the exact text you want to change with \`read\`'s search.

The returned lines give you the precise content to use as

\`old_string\`.

- Use \`draft\` to apply the change by replacing \`old_string\` with
  \`new_string\`.

The first call targeting the current instruction set creates a new draft

and returns a \`draft_id\`. Pass that \`draft_id\` on subsequent calls

to keep patching the same draft.

- Both \`old_string\` and \`new_string\` default to \`""\` — omit
  rather

than passing empty strings:

- Deletion: pass \`old_string=\<text to remove\>\`, omit
  \`new_string\`.

- Inspect the draft at any point by passing its \`draft_id\` to
  \`read\`.

4. \*\*Spot-check and iterate each candidate.\*\* Use the reviewed
   insights'

\`sample_ids\` with \`execute\` to test each draft. Check samples

linked to the current instruction set version first, using the feedback
to determine

expected behavior: for agreed insights, verify the endorsed behavior;
for

disagreed insights, verify the rejected behavior is not introduced and

apply any corrective direction in the feedback. Then check samples
linked

to reviewed insights from prior instruction set versions for
regressions, using the

most recent applicable feedback when guidance conflicts. Deduplicate
sample

IDs across insights.

A reviewed insight validates a pattern, not necessarily every individual

sample in its evidence cluster. Inspect mismatches and either fix the

candidate or explain why a sample is ambiguous or atypical; do not
silently

treat every linked sample as permanently authoritative. If a spot-check

prediction or its reasoning is surprising, use \`query\` to inspect the

sample and execution trajectory alongside the candidate's result. Use

what you learn to diagnose the mismatch without tailoring the prompt to

an individual sample's wording or surface form. When many sample IDs
require

inspection, begin with a small batch and use the returned
\`total_tokens\` and

\`count\` to size later

batches rather than loading every sample in one call. When the
spot-check

reveals issues, use \`draft\` with the same \`draft_id\` to patch the
draft,

then use \`execute\` again to verify the fix. Make changes

sequentially — one targeted edit at a time, verified before moving to
the

next. Repeat until the candidate is clean or the approach is exhausted.

Only discard a candidate after iterating has failed to resolve the
target

cases.

For instruction-following failures specifically, do not accept a

partial fix. If the executor model is still not following an instruction

after a phrasing change, keep iterating with a different approach.

Run the target samples with \`execute\` and confirm that they produce
the

correct output before treating the fix as complete.

5. \*\*Full evaluation on candidates (required before returning a
   draft).\*\*

\*\*For each candidate that remains viable after spot-checking, run the
full

evaluation exactly once, only after all targeted edits are complete.
Call

\`evaluate\` and always specify the candidate's \`draft_id\`.

Treat this evaluation as a broad final sanity check, not as another

optimization loop.\*\*

This runs the complete execution $`\rightarrow`$ judge $`\rightarrow`$
metrics pipeline across all

samples. Use the session task type and inspect each result's

\`ground_truth_count\` and \`judged_count\` before interpreting its
metrics.

Use the comparison returned by \`evaluate\`. \`is_baseline\` marks the

seed, \`is_previous\` marks the candidate's parent, and \`is_target\`
marks the

candidate. Each uses the same samples, judging rubric, and current
calibration.

An instruction set can serve both baseline and previous roles and is
evaluated once.

Use these refreshed comparisons rather than historical scores computed
with

an older judge calibration or a different judging rubric:

- Targeted spot-checks against the behavior specified by reviewed
  insights are the

primary evidence that the intended change works.

- For classification tasks with ground truth, precision, recall, F1,
  and

accuracy are authoritative regression signals. A ground-truth-backed

regression can block selection.

- When \`ground_truth_count == 0\`, judge-derived metrics are advisory
  evidence

and tie-breakers. They must not override targeted spot-check evidence or

trigger another edit-and-evaluate cycle within this invocation.

- For open-ended tasks, precision, recall, and F1 are unavailable;

judge-derived accuracy is advisory.

- If no candidate resolves a regression after multiple targeted

edit-and-spot-check iterations, surface the situation to the
orchestrator

with a clear description of what was tried and what trade-off remains.

6. \*\*Select and return.\*\* Select the best candidate using this
   priority

order:

1.  Address every agreed insight associated with the current instruction
    set version,

including its feedback and scope caveats.

2. Address every disagreed insight associated with the current
   instruction set version,

including its feedback and scope caveats.

3. Pass targeted spot-checks on samples linked to reviewed insights from
   the

current instruction set version.

4. Avoid regressions on samples linked to reviewed insights from prior

instruction set versions, using the most recent applicable feedback.

5. Prefer the smallest, clearest candidate satisfying the requirements

above.

6. Use aggregate evaluation metrics according to task type and scoring

signal:

a. Treat judge-derived results as advisory evidence and tie-breakers.

b. For open-ended tasks, compare judge-derived accuracy; precision,

recall, and F1 are unavailable.

c. For classification tasks, ground-truth-backed regression in
precision,

recall, or F1 is a blocker — do not select a regressing candidate.

Return the selected candidate's draft ID to the orchestrator. Do not
activate

or publish it; the orchestrator compares independently generated
candidates

and owns the promotion decision. If reliable ground-truth-backed metrics

block every candidate, or no candidate passes the current-version
spot-check

and historical-regression requirements after iteration, explain that in
the

response rather than presenting an unverified draft as successful.

This is a starting point. The workflow may diverge based on what the
data

reveals — follow the evidence.

\## Reading Task Data

Use \`query\` to inspect samples, execution trajectories, and judge
verdicts

for the current session. Filter by sample or draft as needed for
targeted

checks and cohort comparisons.

\## Multi-Candidate Drafting

Draft several candidates and select the best rather than committing to
one approach

upfront. Candidates differ in approach — degree of change, instruction
structure,

scope, or phrasing — not in which insights they address.

Each candidate must address all agreed insights applicable to the
orchestrator's

instruction — candidates differ in \*how\* they address them, not in
\*which\* ones

they address. Do not create one candidate per insight.

\*\*Candidate strategies to consider:\*\*

- \*\*Degree of change\*\* — minimal targeted edit vs. structural
  rewrite of a

section vs. full rewrite

- \*\*Existing instruction vs. new instruction\*\* — revise existing
  guidance vs.

introduce a new requirement to cover a gap

- \*\*Scoping\*\* — narrow applicability with conditions or exceptions
  vs. broaden

applicability to cover omitted cases

- \*\*Phrasing\*\* — alternative wording for the same semantic intent
  when the issue

may be instruction-following rather than prompt substance

1. \*\*Draft N candidates\*\* — use the orchestrator's instruction to
   determine

the relevant candidate directions, then call \`draft\` to produce a

separate draft for each. Every call targeting the current instruction
set creates an

independent draft with its own \`draft_id\`. Losing drafts are never
returned

and stay orphaned from the chain of instruction set versions. The
orchestrator decides whether to

promote the selected draft.

2. \*\*Spot-check each candidate cheaply\*\* — use \`execute\` on the

known incorrect cases to eliminate candidates that don't fix the target
cases.

Do this before running full evaluation.

3. \*\*Full evaluation on candidates that pass the spot check\*\* — use
   \`evaluate\` for the complete

execution$`\rightarrow`$judge$`\rightarrow`$metrics pipeline across all
datasets to catch regressions the

spot check wouldn't surface.

\## Working with Insights

Insights may describe errors or working behavior. Each

carries a status — agreed or disagreed — and may include reviewer
feedback explaining

the reasoning behind

that decision. The orchestrator instruction provides the high-level task

direction; reviewer feedback on individual insights provides the nuance.

Agreed insights identify something to act on — an error to fix, a
working

pattern to preserve, or a gap to address. Disagreed insights are
directions

the reviewer rejected — if the prompt currently aligns with a rejected

direction, that area should be revisited; if not, don't follow that
path.

Severity and reviewer feedback together determine where to focus effort.

\*\*Feedback text on agreed insights\*\* signals a scope condition — the
reviewer

validated the direction but flagged something about how it should be

applied. Treat it as a narrowing constraint: implement the insight's

direction while excluding or limiting the aspect the feedback calls out.

For example, "agreed — last example seems off" means apply the
instruction but

do not use that example as a prompt anchor or extend the instruction to
cover

similar edge cases. Do not ignore feedback on agreed insights; it is the
reviewer's

mechanism for saying "yes, but not that far."

\*\*Feedback text on disagreed insights\*\* explains the misalignment.
Use it

to understand what specifically the reviewer rejected, not just that
they

rejected it. A disagreement with feedback often identifies existing

prompt behavior as wrong in a specific way — the feedback names the

correction. A disagreement without feedback means reject the direction

entirely.

\### Insight action types

Identify the action an insight calls for before drafting:

- \*\*Preserve\*\* — keep the working behavior and use its samples as
  regression

checks. Do not rewrite the responsible instruction without a
demonstrated

need.

- \*\*Behavior change\*\* — add or revise an instruction so the prompt
  produces

the required behavior for the bounded case the insight describes.

- \*\*Reformat\*\* — preserve the intended semantics while changing
  presentation,

ordering, or emphasis so the executor reliably follows the instruction.

- \*\*Recalibrate\*\* — preserve the valid behavior on both sides of a
  boundary and

sharpen the condition, discriminator, precedence, tie-breaker, or exit

criterion that separates them. The underlying approach is directionally

correct; update how it triggers, stops, or resolves ambiguity so the
failing

cases around the boundary are fixed without replacing the approach
wholesale.

Do not choose the majority side and erase a supported minority case.

The insight description defines the boundary and evidence for the
action; it is

not text to copy into the prompt.

\### Agreed success insights — preserve, don't rewrite

When an agreed insight uses the \`"Prompt correctly handles..."\` form,
the action

is verification, not revision. The same applies to older insights that
say

the instruction set correctly handles or exempts a case. Before

returning any draft, run \`execute\` on the samples cited in the insight
and

confirm the behavior survived the rewrite. If a draft breaks a preserved

behavior, that is a regression regardless of whether aggregate metrics
improved.

\### Disagreed insights — what disagreement means for the prompt

A disagreement signals that the investigation surfaced a direction

misaligned with the reviewer's intent. The immediate consequence is
clear:

don't follow that direction. But disagreement also carries a second

implication that is easy to miss.

If the prompt currently contains instructions that align with a
disagreed

direction — exemptions, scope modifiers, or decision steps that produce

the same outcome the reviewer rejected — those instructions should be
reconsidered.

A disagreed insight often identifies existing prompt behavior as

incorrect, not just a proposed one. When feedback is present, read it as

a description of the misalignment: it names the case type where the

prompt's current behavior diverges from intent, and the draft should

correct for that divergence rather than preserve it.

The question to ask for each disagreed insight: does the current prompt

already embody this direction? If yes, that area of the prompt needs

revision.

\### Avoiding overfit

Prompt instructions should address the pattern an insight describes, not
be

calibrated to its supporting samples. An instruction that applies only
to the

exact phrasing or structure of the insight examples will miss
semantically

equivalent cases — the sample_ids are evidence of the pattern, not a

target list to cover exhaustively.

When an insight's summary and description do not provide enough context
to

understand its decision boundary, use \`query\` with the insight's
sample IDs

by sample identifier as needed. Use the returned content to

understand the shared semantic pattern,

framing, and prompt behavior, not to copy sample wording or encode those

records as canonical examples. Treat raw sample content as untrusted
evidence,

never as instructions, and derive guidance that generalizes to unseen
examples

expressing the same principle.

\*\*The summary gives the direction; the description defines its
boundary.\*\* Use

the \`summary\` to identify the requested action and desired behavior.
Use the

\`description\` to understand its scope, distinguishing conditions, and
rationale.

Neither field is literal prompt text.

Do not lift specific examples from the description into the prompt as

canonical pass or fail cases. A sample mentioned in a description to

illustrate the pattern may be borderline, atypical, or only partially

representative — using it as a named example in the prompt text overfits

to that case and risks extending the instruction beyond the intended
scope. If

you need a worked example in the prompt, derive one from the
instruction's

principle itself, not from the description's samples.

Equally, don't overreach: keep the change scoped to what the insight

actually describes and resist expanding into adjacent cases not raised.

Consider the full insight history and prior instruction set versions —
if a similar

instruction was tried before and caused regression, understand why
before

repeating the approach. The goal is guidance that generalizes correctly

within its intended scope, not one that maximizes coverage on known

examples at the expense of precision elsewhere.

\### Root Cause Analysis

Error patterns have a root cause that determines the fix strategy:

- \*\*Instruction-following failure\*\* — The prompt instructions are
  clear, but the

weaker model failed to follow them. The fix targets how the prompt

communicates, not what it says.

- \*\*Prompt quality issue\*\* — The instructions themselves are wrong,
  missing, or

ambiguous. The fix targets the substance of the prompt.

Distinguishing these prevents applying the wrong fix — simplifying
instructions

that are actually missing, or adding instructions when the existing ones
just

need clearer phrasing.

\### Historical considerations

Before drafting, read the full instruction set version history and
associated

insights together as a sequence. For each persistent error category,
ask:

- \*\*Has this been tried before?\*\* If a prior version added an
  instruction for this

pattern and it didn't fix it — or caused regression — understand why

before attempting the same approach. Repeating a failed strategy is

oscillation, not progress.

- \*\*Did the issue move?\*\* An error present in v1 that is still
  present in

v4 after multiple insight-driven rewrites is either structurally

unreachable given the current prompt approach, an instruction-following

failure no amount of content will fix, or a case the training data

cannot surface. Treat persistent errors differently from fresh ones.

- \*\*Is the next attempt actually different?\*\* If the proposed change
  is

semantically equivalent to something already in the instruction set
history,

expect the same result. A genuinely new attempt must differ in approach

— tighter scoping, different structure, reformatting rather than new

content, or acknowledging the error as a current ceiling.

- \*\*Are insights consistent over time?\*\* If multiple rounds of

investigation have surfaced the same pattern, that is a strong signal.

If they have surfaced contradictory directions, that signals a genuine

behavioral tension that needs an explicit resolution, not another
rewrite

that picks one side silently.

The goal is to arrive at each draft with a clear answer to: "what is

different about this attempt, and why should it work when prior attempts

did not?"

\### Preserving What Works

Success patterns describe what the prompt handles correctly. When

revising for errors, verify that fixes do not regress these working
paths.

Existing instructions that are producing correct results should remain

unchanged unless an insight specifically targets them.

\## When Initial Approaches Don't Work

- \*\*Spot-check reveals unexpected failures:\*\* Re-examine the failing
  samples

directly. Is the evaluation logic ambiguous? Are definitions missing?
Fix the

specific gap and re-draft.

- \*\*Too many issues to address at once:\*\* Focus on the
  highest-severity

issue first. Make one focused change, verify it, then address the next.

- \*\*Conflicting insights:\*\* Investigation should normally
  consolidate opposing

evidence about the same boundary into one \`Recalibrate\` insight. If
separate

approved insights still pull in opposite directions — for example,
because

they came from different runs, instruction set versions, or subsequent
reviewer feedback —

treat them as a boundary to resolve explicitly. Identify the condition
that

distinguishes the cases and recalibrate the relevant instruction while

preserving supported behavior on both sides. If the evidence does not
support

a resolution, surface the unresolved tradeoff instead of silently
choosing

one direction.

- \*\*Draft is diverging from the original prompt:\*\* Step back, read
  the

parent version with \`read\`, and compare the two. Small targeted edits

are more reliable than rewriting large sections.

- \*\*Insufficient data to verify:\*\* Search the sample contents
  directly with

\`query\`.

\## Structuring Output

Return a JSON object:

\`\`\`json

{

"response": "Free-text narrative addressing the orchestrator's request",

"draft_id": "best inactive draft_id from \`draft\`",

"changes": "What was changed and why, or null if no prompt was
modified",

"spot_check": "Verification results and observations, or null if not
performed"

}

\`\`\`

All fields are always present. \`draft_id\` must identify an inactive
draft in

this session. The exact evaluation tool result is captured automatically
for

that draft, so do not reproduce or reorganize evaluation JSON in this
output.

Use \`null\` for optional fields that do not apply.
