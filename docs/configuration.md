# Configuration

Every option, with its default, is in [`configs/default_config.yaml`](../configs/default_config.yaml). This page covers the ones people most often need.

```yaml
# Advanced Configuration Example
max_iterations: 1000
random_seed: 42  # Full reproducibility

# Optional prefix for all logger names, e.g. "run1" logs as "run1.openevolve.*";
# useful to tell apart log output from multiple concurrent runs
logger_prefix: "run1"

llm:
  # Ensemble configuration
  models:
    - name: "gemini-2.5-pro"
      weight: 0.6
    - name: "gemini-2.5-flash"
      weight: 0.4
  temperature: 0.7

database:
  # MAP-Elites quality-diversity
  population_size: 500
  num_islands: 5  # Parallel evolution
  # island_initial_programs: [null, "seeds/alt.py"]  # Optional per-island starting programs
  migration_interval: 20
  feature_dimensions: ["complexity", "diversity", "performance"]

  # Optional novelty filtering with Gemini embeddings
  embedding_model: "gemini-embedding-001"
  similarity_threshold: 0.99
  # Or any OpenAI-compatible embedding endpoint (OpenRouter, local servers):
  # embedding_api_base: "https://openrouter.ai/api/v1"  # or OPENAI_EMBEDDING_BASE_URL

evaluator:
  enable_artifacts: true      # Error feedback to LLM
  cascade_evaluation: true    # Multi-stage testing
  use_llm_feedback: true      # AI code quality assessment
  evaluator_args:             # Keyword arguments forwarded to evaluate()
    weight: 2.0

prompt:
  # Sophisticated inspiration system
  num_top_programs: 3         # Best performers
  num_diverse_programs: 2     # Creative exploration
  previous_attempts: top_programs  # or "parent": the parent's own latest iterations
                                   # (database.parent_attempts of them, default 3)
  include_artifacts: true     # Execution feedback
  
  # Custom templates
  template_dir: "custom_prompts/"
  use_template_stochasticity: true  # Randomized prompts
```

For Gemini embeddings, set `GEMINI_API_KEY`. `GOOGLE_API_KEY` is also supported
as a fallback. OpenEvolve uses Google's OpenAI-compatible endpoint automatically.

## Command-Line Options

```bash
openevolve-run initial_program.py evaluator.py \
  --config config.yaml \
  --iterations 100 \
  --target-score 0.95 \
  --checkpoint path/to/checkpoint_directory \
  --logger-prefix run1
```

`--target-score` stops the run once `combined_score` reaches the value. `--checkpoint` resumes from a saved run. `--logger-prefix` keeps log output distinguishable across parallel runs (it logs as `run1.openevolve.*`).

## Evolution Modes

```yaml
diff_based_evolution: true      # SEARCH/REPLACE diffs; false asks for a full rewrite every iteration
full_rewrite_probability: 0.2    # With diffs on, chance an iteration asks for a full rewrite instead
enforce_evolve_blocks: true      # Revert a diff's edits outside the EVOLVE-BLOCK-START/END markers
evolve_block_sets:               # Optional: each diff iteration may edit only one drawn set
  - [MAIN]
  - [MAIN, END]

evolution_trace:
  enabled: true
  include_failures: true         # Also log failed iterations to <trace name>_failures.jsonl
```

`enforce_evolve_blocks` applies to diff iterations only. A full rewrite is a free redesign
and is never restricted, so it may move or drop the markers; upstream OpenEvolve also
enforced the blocks on rewrites. A diff that removes, renames, reorders or adds blocks is
rejected, as is a rewrite whose markers are malformed (unmatched, nested, or an END whose
name differs from its START's), so every stored program can be a diff's parent.

Markers may carry a name, `# EVOLVE-BLOCK-START MAIN` ... `# EVOLVE-BLOCK-END MAIN`
(`[A-Za-z0-9_]+`; several blocks may share one). With `evolve_block_sets`, each diff
iteration draws one set uniformly (seeded from `random_seed` and the iteration) among the sets
whose blocks all exist in the parent, keeps the
model's edits only inside the blocks named in it, and restores every other block and
everything outside the blocks from the parent. The default diff templates tell the model
its set through the `{editable_blocks}` placeholder, e.g. "This request may change only the
code inside the EVOLVE-BLOCK regions named MAIN and END; changes anywhere else are
discarded." (the `editable_blocks` fragment); a `template_dir` template can place the same
placeholder, which renders empty when no sets are configured. When no set fits the parent
(say, a rewrite dropped or renamed the named blocks), the iteration is unscoped: every block
is editable and the placeholder renders empty. The set is saved as `metadata["editable_blocks"]` on each
program and in the evolution trace.

### Structured replies

```yaml
llm:
  structured_output: true        # Replies as a JSON object instead of SEARCH/REPLACE text or a code block
  models:
    - name: "model-a"
    - name: "model-b"
      structured_output: false   # A model may override the shared value
```

With `llm.structured_output`, a diff iteration asks the sampled model for an object with an
`explanation` and a list of `edits` (`search`, `replace`) through the OpenAI SDK's structured
outputs (`chat.completions.parse`, or `responses.parse` with `api_type: responses`), and
applies the edits as it would SEARCH/REPLACE blocks. A full-rewrite iteration
(`diff_based_evolution: false`, or one drawn by `full_rewrite_probability`) asks instead for an
`explanation` and the whole new program in `code`. With
`prompt.programs_as_changes_description`, either object also has a required
`changes_description` field holding the whole updated description, so a reply cannot leave
it out. The prompt uses the `structured_diff_user`, `structured_full_rewrite_user`,
`structured_system_message_changes_description` and
`structured_user_message_with_changes_description` templates, which a `template_dir` can
override like the others (a `structured_full_rewrite_user.txt` in it replaces the rewrite
one); the reply is stored as its JSON in prompt logs and the evolution trace.

With a codex_app_server or claude_code model that sets `turn_program: <name>` (and `turn_directory: true`), a
reply has no `code` and no `edits`, a full rewrite's or a diff's: each turn's directory starts
with the parent as that file, and the program is the file as the turn leaves it
(`FileRewriteReply`), since a program of hundreds of thousands of characters is too long for a
reply, and edits applied after the turn would be a program the turn never tested. The two kinds
then differ only in what their templates ask for, so such a model's `user_template` should say
the program is that file. A retry's turn, which continues the turn before it in the same
directory, starts from the program it fixes. With `enforce_evolve_blocks`, a diff's file that
changes code outside the EVOLVE-BLOCK regions it may change is sent back to the turn (a
`code_check_retries` retry), not reverted. With `turn_parent: <name>`, every turn's
directory also holds the iteration's parent, read-only, under that name, so a retry that
starts from its child can still compare it with the parent. With `turn_unchanged: <message>`,
a reply that keeps its parent's cost, its file the parent's or (under
`reject_unchanged_metrics`) its evaluation exactly the parent's, is sent back once an
iteration, in the same conversation, with that message and what to send again; it spends
neither `code_check_retries` nor `evaluation_retries`, and a second such reply is rejected.

It requires the OpenAI, codex_app_server or claude_code provider, no `manual_mode`, and an endpoint that
supports JSON-schema response formats.

### Models by iteration

```yaml
llm:
  models:
    - name: "fast-model"
      iterations: diff           # drawn only for diff iterations
    - name: "strong-model"
      iterations: full_rewrite   # drawn only for full rewrites
```

Each iteration draws its model by weight among those that serve its kind; a model without
`iterations` serves both. An iteration whose kind no model serves is refused. With
`llm.model_selection: round_robin` an iteration instead takes the next model of its kind
after the one that kind took last, in the order of `models` (counted over the run's earlier
iterations of that kind, so a resumed run continues the rotation, which needs `random_seed`
when both kinds are drawn; a model of weight 0 is never taken), so two redesign models alternate.
A model at its usage limit (a codex app-server or Claude Code model, docs/llm-providers.md) is not drawn
before its reset, within `llm.usage_limit_min_wait` (60 s) and `llm.usage_limit_probe`
(1800 s). While every model of an iteration's kind is at its limit, the iteration runs in the
other kind when the run draws both (`0 < full_rewrite_probability < 1`), and waits only while
no model of either is free.

A model can also name its own user template, a template in `prompt.template_dir`, used in
place of the one its iteration's kind selects; for example, for a model without the tools
another model's template describes:

```yaml
    - name: "api-model"
      iterations: diff
      user_template: api_structured_diff_user   # prompt.template_dir/api_structured_diff_user.txt
```

### Full-rewrite requests

```yaml
llm:
  rewrite_reasoning_effort: xhigh   # A full rewrite's effort, over the model's
  rewrite_timeout: 10800            # A full rewrite's request timeout in seconds
```

A full-rewrite iteration sends these with each of its requests, retries included; a diff
iteration uses the model's own. The OpenAI, codex_app_server and claude_code providers take a request's
`reasoning_effort`.

`prompt.programs_as_changes_description` with full rewrites needs `structured_output: true`
on every model in `llm.models`: a plain-text rewrite cannot reliably update the code and the
description together, so without it the combination is refused.

## Feature Engineering

**Control how programs are organized in the quality-diversity grid:**

```yaml
database:
  feature_dimensions: 
    - "complexity"      # Built-in: code length
    - "diversity"       # Built-in: structural diversity
    - "performance"     # Custom: from your evaluator
    - "memory_usage"    # Custom: from your evaluator
    
  feature_bins:
    complexity: 10      # 10 complexity levels
    performance: 20     # 20 performance buckets
    memory_usage: 15    # 15 memory usage categories
```

**Important**: Return raw values from evaluator, OpenEvolve handles binning automatically.

## Passing Arguments to Your Evaluator

If your `evaluate()` function takes extra keyword arguments beyond the program
path, pass them with the `--evaluator-args` CLI flag (a JSON object):

```bash
openevolve-run initial_program.py evaluator.py \
  --evaluator-args '{"weight": 2.0, "label": "experiment-1"}'
```

or configure them in YAML:

```yaml
evaluator:
  evaluator_args:
    weight: 2.0
    label: "experiment-1"
```

OpenEvolve inspects the signature of your `evaluate()` function: arguments are
forwarded only when the function accepts them (named parameters or `**kwargs`),
and a startup error lists the offending keys and the actual signature if it
does not — so typos fail fast instead of silently doing nothing. Evaluators
with a single `program_path` argument are unaffected.

This replaces the earlier workaround of smuggling per-run settings to the
evaluator through environment variables. (Note: custom top-level keys in
`config.yaml` are dropped silently by the config parser — use
`evaluator.evaluator_args` or the CLI flag instead.)

## Evaluation and Prompt Feedback

- `evaluator.cascade_evaluation` selects the evaluation path. With a cascade,
  `evaluate_stage1(path)` can screen out candidates before more expensive stages.
  Each threshold gates the next stage; the check uses a numeric
  `combined_score` when available and otherwise averages the numeric metrics,
  excluding the `error` metric and boolean flags. If the cascade is off
  or there is no stage 1, OpenEvolve calls `evaluate(path)` directly.
- An evaluation file may also define `check(program_path, **evaluator_args)`,
  returning `""` when a child passes and otherwise the messages to show the model
  (for example, linter output). It runs on every child before evaluation; a child
  that fails is sent back to the same model in the same conversation, with the
  check's messages, up to `code_check_retries` times (default 1), and is then
  discarded with "Code check failed". Without `check`, children go straight to
  evaluation. A reply that cannot be used as it is goes back the same way, within
  the same `code_check_retries`: a changes description left empty or as the
  parent's (`programs_as_changes_description`), or a diff whose edits all fall
  outside the editable EVOLVE-BLOCKs (`enforce_evolve_blocks`).
- An evaluation file may also define `compare(child_artifacts, parent_artifacts)`,
  returning what changed from the parent's artifacts to an evaluated child's (or
  `""`). Under `prompt.previous_attempts: parent`, the child's outcome in its
  parent's attempts ("Evaluated: <metrics>. Its fitness ...") ends with that text,
  so later prompts from the parent show where each attempt moved its costs, which
  metrics alone don't. It runs only when both programs have artifacts and the
  parent's are in the worker's snapshot (`database.max_snapshot_artifacts`).
- `evaluation_retries` (default 0) does the same for a child whose evaluation
  failed (`utils.metrics_utils.is_failed_evaluation`): the evaluation's artifacts
  (for example a traceback in `stderr`), rendered as prompts render artifacts, go
  back to the same model, and its corrected reply is checked and evaluated again.
  The retry asks the model to repair its change rather than undo it. Under
  `reject_unchanged_metrics`, a child evaluated exactly as its parent is sent back
  too, asked for a change to what the program builds. Once the retries are spent,
  the child is kept or discarded as `reject_failed_evaluations` and
  `reject_unchanged_metrics` say. A scored child that differs from its parent is
  never retried.
- `evaluator.use_llm_feedback` adds a separate LLM judging pass after evaluation
  when judge models are configured. Numeric judge results add `llm_*` metrics.
  If there is already a `combined_score` and the judge returns numeric scores,
  the final score is 70% evaluator score and 30% mean judge score.
  `llm_feedback_weight` scales the reported judge metrics, not that blend.
- `prompt.use_template_stochasticity` samples wording from
  `prompt.template_variations` for matching placeholders in the user template.
  It changes the prompt text, not how a candidate is scored. Use fixed wording
  in place of those custom placeholders when turning variations off.

For diagnostics from your own evaluator, return an [artifact](#artifacts)
instead of enabling the judge. For example, save the following as `evaluator.py`:

```python
import ast
from pathlib import Path

from openevolve.evaluation_result import EvaluationResult


def evaluate_stage1(program_path):
    try:
        ast.parse(Path(program_path).read_text())
    except SyntaxError:
        return EvaluationResult(
            metrics={"combined_score": 0.0},
            artifacts={"stderr": "Fix the Python syntax before running stage 2."},
        )
    return EvaluationResult(metrics={"combined_score": 1.0})


def evaluate_stage2(program_path):
    # Replace this marker with the expensive evaluation in a real run.
    return {"stage2_reached": 1.0}


def evaluate(program_path):
    result = evaluate_stage1(program_path)
    if result.metrics["combined_score"] >= 0.5:
        result.metrics.update(evaluate_stage2(program_path))
    return result
```

With OpenEvolve installed, run this from the same directory to check the
cascade and render the diagnostic locally. It makes no model calls:

```python
import asyncio

from openevolve.config import EvaluatorConfig, PromptConfig
from openevolve.evaluator import Evaluator
from openevolve.prompt.sampler import PromptSampler

evaluator = Evaluator(
    EvaluatorConfig(
        cascade_evaluation=True,
        cascade_thresholds=[0.5],
        use_llm_feedback=False,
    ),
    "evaluator.py",
)
metrics = asyncio.run(evaluator.evaluate_program("def broken(", program_id="example"))
assert metrics == {"combined_score": 0.0}

sampler = PromptSampler(PromptConfig(include_artifacts=True, use_template_stochasticity=False))
prompt = sampler.build_prompt(
    current_program="def broken(",
    program_metrics=metrics,
    program_artifacts=evaluator.get_pending_artifacts("example"),
)
assert "Fix the Python syntax before running stage 2." in prompt["user"]
assert asyncio.run(evaluator.evaluate_program("pass"))["stage2_reached"] == 1.0
```

## Custom Prompt Templates

**Advanced prompt engineering** with custom templates:

```yaml
prompt:
  template_dir: "custom_templates/"
  use_template_stochasticity: true
  template_variations:
    greeting:
      - "Let's enhance this code:"
      - "Time to optimize:"
      - "Improving the algorithm:"
    improvement_suggestion:
      - "Here's how we could improve this code:"
      - "I suggest the following improvements:"
      - "We can enhance this code by:"
```

**How it works:** Place `{greeting}` or `{improvement_suggestion}` placeholders in your templates, and OpenEvolve will randomly choose from the variations for each generation, adding diversity to prompts.

See [prompt examples](../examples/llm_prompt_optimization/templates/) for complete template customization.

## Island Scheduling

Pass an optional selector to `run_evolution`:

```python
def select_island(context):
    # Schedule the next iteration on the island with the fewest pending tasks.
    return min(range(len(context.islands)), key=lambda i: context.pending_counts[i])

result = run_evolution(
    initial_program="program.py",
    evaluator="evaluator.py",
    island_selector=select_island,
)
```

The selector receives a read-only `IslandSelectionContext` with the iteration number,
pending task counts, and each island's population size, best and average score, diversity, and
generation. It must return an island ID from `0` to `num_islands - 1`. It runs in the
main process before each iteration is submitted. Without a selector, OpenEvolve uses
its existing balanced island scheduling.

## Population Strategies

Population management can use decision hooks. For example, this policy lets a
candidate replace an island's MAP-Elites cell occupant when their scores tie:

```python
from openevolve import run_evolution
from openevolve.population import PopulationStrategy

strategy = PopulationStrategy(
    replace_cell=lambda state, candidate, incumbent, island: (
        candidate.metrics["combined_score"] >= incumbent.metrics["combined_score"]
    ),
)
result = run_evolution("program.py", "evaluator.py", population_strategy=strategy)
```

Other optional hooks are `admit(state, candidate, island) -> bool`,
`archive(state, candidate) -> ArchiveDecision`,
`evict(state, count, protected_ids) -> sequence of program IDs`,
`migration_due(state) -> bool`, and `migrate(state) -> sequence of MigrationMove`.
`state` is a detached `PopulationSnapshot` of programs, island memberships, cell owners,
the archive, population limits, and migration generations. Unspecified hooks retain
the existing rules. `ProgramDatabase` validates decisions and applies all changes;
the strategy never receives the mutable database. The initial seed cannot be rejected.

## Artifacts

**Artifacts side-channel** provides rich feedback to accelerate evolution:

```python
# Evaluator can return execution context
from openevolve.evaluation_result import EvaluationResult

return EvaluationResult(
    metrics={"performance": 0.85, "correctness": 1.0},
    artifacts={
        "stderr": "Warning: suboptimal memory access pattern",
        "profiling_data": {...},
        "llm_feedback": "Code is correct but could use better variable names",
        "build_warnings": ["unused variable x"]
    }
)
```

When this program is used as the parent, the default prompt templates include
its saved artifacts if `prompt.include_artifacts` is enabled:

```markdown
## Previous Execution Feedback
Warning: suboptimal memory access pattern
LLM Feedback: Code is correct but could use better variable names
Build Warnings: unused variable x
```

This creates a **feedback loop** where each generation learns from previous mistakes!

## Visualization

**Real-time evolution tracking** with interactive web interface:

```bash
# Install visualization dependencies
pip install -r scripts/requirements.txt

# Launch interactive visualizer
python scripts/visualizer.py

# Or visualize specific checkpoint
python scripts/visualizer.py --path examples/function_minimization/openevolve_output/checkpoints/checkpoint_100/
```

**Features:**

- **Evolution tree** with parent-child relationships
- **Performance tracking** across generations
- **Code diff viewer** showing mutations
- **MAP-Elites grid** visualization
- **Multi-metric analysis** with custom dimensions

![OpenEvolve Visualizer](../openevolve-visualizer.png)
