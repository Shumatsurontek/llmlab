# Axis 09 — Restrictions on AI-R&D work: what is documented

Retrieved 2026-12-20. Ledger: `claims.toml` (48 claims: 24 confirmed, 12 reported, 7 interpretations, 5 scenarios).

The announcement described at the top of the brief is real and the brief reports it accurately, but incompletely. Anthropic's own post of 2026-12-18 confirms the five blocked areas, their application at every model size, automatic fallback in the apps and opt-in on the API (c01–c04). Two things the brief does not say are already in force today: training changes that limit what released models know about pretraining methods, architectures and kernels since Claude Fable 5.2 (c07), and narrower "frontier LLM development" classifiers on Fable 5.x, Opus 5.5 and Sonnet 5.5 (c11, c12).

Method and its limits. Anthropic, OpenAI, Google, Meta and Mistral pages were read as raw page text, PDFs included. The 15 secondary articles were read through a summarising fetch tool; the passages cited here were re-checked against raw page text for nine of them (Data Studios, 7minAI, Arageek, Trending Topics, IBTimes Australia, CellCog, Startup Fortune, Talk With Tech, Implicator) and not for the other six. One article could not be opened (HTTP 403) and is not used.

Where each brief question is answered:

| Brief question | Claims |
|---|---|
| 1. What is blocked | c02, c03, c06, c11, c12 |
| 2. How it is detected | c13, c19 |
| 3. Apps vs API | c04, c14, c15, c16 |
| 4. What fallback means | c04, c11, c12, c39 |
| 5. Which model tiers | c02, c11, c12, c40, c45 |
| 6. Why regardless of model size | c02, c05, c41 |
| 7. Stated justification | c08, c09, c18 |
| 8. What may come next | c03, c44–c47 |
| 9. Impact on independent researchers | c05, c35, c42 |
| 10. Other labs | c20–c24, c36, c43, c48 |

## Confirmed facts

Every statement here was read on a page published by the lab concerned.

**The announcement (2026-12-18).**
- Anthropic published "Expanding our safeguards on AI research", signed by Sam McCandlish, Co-Founder and Responsible Scaling Officer (c01).
- Starting with its next Opus model, Anthropic will block work on LLM pretraining data, tokenizers, model architectures, optimizers and scaling, at all model sizes (c02).
- Most RL and kernel work will not be blocked on the next Opus; Anthropic expects to add blocks to future models, possibly including RL (c03).
- The blocks are visible. In the post's words: "Blocked work will fall back to an earlier Claude model automatically in our apps, and API developers can opt in." (c04)
- The blocks apply to all users by default. Anthropic gives two reasons, that it often cannot tell who is behind a request and that compute multipliers spread quickly, and accepts that some legitimate research and sometimes unrelated work will be blocked (c05).
- Coding and ML work on non-LLM models is not targeted, but the blocks may flag unintended work, especially work related to LLM training (c06).
- The post does not name the next Opus model, its release date or the fallback model, and does not mention fine-tuning, Sonnet, Haiku or any exemption programme for researchers (c19).

**A second measure, already in force.**
- Since Claude Fable 5.2 (November 2026), training changes limit how much each released model improves at developing pretraining methods, AI architectures and kernels. They are part of the model, not triggered by requests. The stated ceiling for both measures is roughly the capability of Claude Opus 5.5 (c07).

**Classifiers that already exist on shipped models.**
- Fable 5, 5.1 and 5.2 fall back on a narrow set of frontier LLM development tasks; the published examples are distributed training infrastructure, ML accelerator design and kernel development for certain non-standard chips. These requests currently fall back to Opus 5 (c11).
- Opus 5.5 has classifiers of the same kind and falls back to Opus 5. Opus 5 has none. Sonnet 5.5 has them and falls back to Sonnet 5 (c12).
- Detection is by automated classifiers run on every request. They review everything the model reads, including memory, connector content, web results and files, so content the user did not type can trigger a block (c13).

**Apps versus API.**
- Apps, Claude Code included: switching is on by default, the request is re-run on the fallback model in the same conversation with a notice and a model label, and the user can turn switching off (c14). The Fable help page puts the split in one sentence: "Automatic model switching is active by default in Claude apps and must be configured in the API."
- API: no automatic switching. A decline is an HTTP 200 with `stop_reason: "refusal"` and a category, here `frontier_llm`, which the documentation describes as: "The request might involve work that could speed up frontier AI development." Fallback is opt-in through the beta `fallbacks` parameter or a client-side retry, and may behave differently on other cloud platforms (c15).
- A `frontier_llm` refusal is billed even when it arrives before any output; the fallback response is billed separately at the fallback model's rates, with a credit for the cache miss (c16).

**Stated justification.**
- Models are getting better at finding "compute multipliers". If these become easy to discover, Anthropic names three risks: dangerous models spread, progress outpaces human control, China catches up (c08).
- On 2026-12-10 Anthropic moved its assessment of catastrophic risk from automated AI R&D from "low" to "uncertain", and its risk update names safeguards against frontier AI R&D on externally deployed models as a precaution (c18).
- Anthropic's internal research models are exempt. The post lists self-imposed measures instead: its next major pretraining run delayed by at least six weeks, to January 2027, and a 14-day waiting period under test (c09).
- Contractual basis: the Commercial Terms already forbid using the services to train competing AI models, and the Usage Policy forbids training a model on outputs without authorization. The Fable 5 system card presents the classifiers as enforcement of that restriction (c17).

**The June 2026 reversal.**
- Anthropic states that in June it launched a safeguard that weakened Claude's responses without telling users, then changed it to a visible fallback. The Fable 5 system card changelog of 2026-06-11 records the replacement of the initial safeguards, which "involved runtime modification of Claude's capabilities" (c10).

## Reported, unconfirmed

Stated by press, blogs or newsletters. Where they disagree, both versions are listed and neither is chosen.

**Which model do blocked requests fall back to?**
- Version A: Opus 4.8, in coverage of June 2026 (c25).
- Version B: unnamed, "an earlier Claude model", in coverage of December 2026; Data Studios reports that Anthropic has not said which (c26).
- Primary pages say Opus 5 or Sonnet 5 for today's classifiers (c11, c12) and name no model for the next Opus (c19). The versions describe different dates and different mechanisms; see c38.

**What did the June safeguard target?**
- Version A: frontier-scale LLM data pipelines and kernel development (c27).
- Version B: queries classified as distillation attempts, hitting ML accelerator and training-pipeline work, degraded by prompt modification, steering vectors and parameter-efficient fine-tuning (c28).
- The current system card gives other examples (pretraining pipelines, distributed training infrastructure, ML accelerator design) and no longer describes the degradation methods (c10, c17). The methods in c28 could not be checked against the original card text.

**Are kernels in scope?**
- Version A: most kernel work "stays exempt for now" (c29).
- Version B: kernel work is not blocked on the next Opus but is covered by the training changes (c30).
- Primary pages support a third statement neither version makes: kernel development for certain ML accelerators is already a classifier example on shipped models (c11, c12).

**Was part of the policy reversed after pushback?**
- Version A: yes, in June, within about 48 hours, after criticism from researchers, with an apology (c31). Anthropic confirms the change but its post does not say what caused it (c10).
- Version B: no reversal or softening of the December policy is reported as of 2026-12-20, and no formal response to the backlash (c32).
- An Anthropic employee is reported to have replied on X that the next-Opus restrictions are not aimed at fine-tuning existing models (c33). No Anthropic page says this (c19).

**Reaction and impact.**
- A public backlash under #DeClaude, with cancellations and named critics calling the policy anti-competitive; how many customers actually leave is reported as unclear (c34).
- Impact on academics, startups and independent researchers is asserted as a risk and not measured. One outlet's own estimate puts an always-refused API workload at 53% more expensive through fallback (c35).
- No other lab is reported to have adopted a comparable block; whether any will is reported as an open question (c36).

## Interpretations

My readings of the confirmed facts. They are not stated by any source.

- The brief is accurate on what it says and silent on what already applies: training changes since Fable 5.2 and classifiers on Fable 5.x, Opus 5.5 and Sonnet 5.5 (c37). Any axis of this knowledge base drafted with Fable 5.2 already sits under the limits of c07.
- The contradictions over the fallback model and over kernels come from three mechanisms being reported as one: classifiers on shipped models, the announced next-Opus blocks, and the training changes. Each has its own scope, date and fallback (c38).
- Fallback is a capability ceiling, not a refusal of the topic. Flagged work is served at the level and price of the earlier model, and on the API the refusal itself is billed (c39).
- The mechanism is not Opus-specific. The new blocks are announced for the next Opus only, but the same family of classifier already runs on a Sonnet-tier model. Nothing found says whether Haiku 5.5 runs one (c40).
- The all-sizes rule follows from the threat model: the post treats compute multipliers as ideas found in cheap experiments, so a small run can produce a result that transfers to frontier training. The post offers no separate argument about size (c41).
- The five blocked areas are the core technical axes of this lab. On the next Opus and after, expect assistance there at the level of an earlier model, false positives on adjacent work, and no published exemption route (c42).

## Scenarios

Possible futures. None is announced unless stated.

- Blocks extend to RL work on a later model. This is the only extension Anthropic itself names as possible (c44).
- The five-area blocks reach successors of the Fable, Sonnet or Haiku tiers. Not announced (c45).
- Kernel work moves from training changes to explicit blocks, or the blocks narrow as accuracy improves. The published text is compatible with both (c46).
- Anthropic opens a verification programme for AI researchers, as it has for cybersecurity and life sciences. Not announced, and its stated reason for blocking everyone argues against it (c47).
- Other frontier labs adopt comparable blocks, voluntarily or under legislation of the kind Anthropic says it supports (c48).

## Other labs

Each row comes from the lab's own policy page.

| Lab | What its page restricts | What it does not restrict | Claim |
|---|---|---|---|
| OpenAI | Using models or outputs to produce training material or signals for models meant as substitutes for OpenAI's; using Output to develop competing models | "You may use OpenAI models for research, software development, model evaluation and benchmarking, and product development, within these boundaries." | c20 |
| Google (Gemini API) | "You may not use the Services to develop models that compete with the Services"; reverse engineering or extraction | No topic-level limit on ML research found on the page | c21 |
| Google DeepMind | Nothing on users: the Frontier Safety Framework sets ML R&D capability thresholds and safety case reviews for DeepMind's own launches and internal deployments | User requests | c22 |
| Meta (Llama 4) | No AI-development prohibition in the Acceptable Use Policy; the licence requires a "Llama" name prefix on distributed models trained with Llama outputs | Training or improving other models | c23 |
| Mistral AI | No AI-development prohibition in the Usage Policy; Commercial Terms forbid reverse engineering and training a competing image model on image outputs | Text-model research; open-source models are outside the policy | c24 |

Reading across the rows: the other labs' limits are contractual clauses about competing models or output use. None of the pages describes a classifier that blocks assistance with LLM pretraining topics (c43, interpretation).

Not covered: Meta's and Mistral's frontier-risk frameworks were not opened (Meta's `ai.meta.com` pages returned HTTP 400), and xAI and NVIDIA appear only in reported reactions (c36). Google and Meta URLs in the ledger redirect to `aistudio.google.com` and `dev.meta.ai`.

## Open questions

Looked for in primary sources and not found:

1. Which model is "the next Opus", when it ships, and which earlier model its blocked work falls back to (c19).
2. A definition of the boundary. No primary page says whether fine-tuning, evaluation, inference optimisation or small-model experiments on the five topics are blocked; the only statement on fine-tuning is a reported employee reply (c33).
3. A false-positive rate for the `frontier_llm` classifier, today or planned. Anthropic only says rates are among its lowest and that it is working on accuracy (c05, c16).
4. Whether Haiku 5.5 runs a frontier-LLM classifier, and whether the five-area blocks will reach non-Opus tiers (c40, c45).
5. Whether the existing classifiers on Fable 5.2 and Opus 5.5 will be widened to the five areas, or stay as they are. The post dates the new blocks from the next Opus and says nothing about current models (c02).
6. Behaviour on Amazon Bedrock, Google Cloud and Microsoft Foundry, where fallback "may differ" (c15).
7. Any exemption or verification route for academic or independent AI research (c19, c47).
8. The original, pre-2026-06-11 wording of the Fable 5 system card on how answers were degraded (c10, c28).
9. Any measured effect on researchers, startups or academic labs (c35).
