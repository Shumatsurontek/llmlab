# Axis 06 — Reinforcement learning and post-training

State of the art written on 2026-12-20. References are **unverified** until `scripts/verify-refs` resolves them.
Numbers quoted from papers are the papers' own claims, at the papers' scale. Nothing here was reproduced in this lab.

Scope: how a pretrained language model is changed after pretraining by a reward signal — human preferences,
a model's preferences, or a program that checks the answer. The bound of 12 papers forced exclusions; they are
listed at the end of "Known limits and controversies" and nothing in this document relies on them.

## Foundations

**Setting.** A language model is a policy $\pi_\theta(y \mid x)$ over completions $y$ of a prompt $x$. Post-training
maximises a reward $r(x,y)$ while staying close to a reference policy $\pi_{\text{ref}}$ (usually the model before RL):

$$
\max_{\pi_\theta}\; \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]\;-\;\beta\,\mathbb{D}_{\mathrm{KL}}\big[\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big]
\qquad\Longrightarrow\qquad
\pi^{*}(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\Big(\tfrac{1}{\beta}r(x,y)\Big)
$$

The optimum is known in closed form but the partition function $Z(x)$ is expensive to estimate
[@rafailov2023direct]. The methods of this axis are different ways around that: sample and follow the gradient
(PPO, GRPO), remove $Z$ algebraically (DPO, IPO, KTO), or sample from $\pi_{\text{ref}}$ and filter (best-of-n,
rejection sampling).

**Policy gradient and PPO.** The gradient estimator is
$\hat g = \hat{\mathbb{E}}_t\big[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\,\hat A_t\big]$, with $\hat A_t$ an
estimate of the advantage. PPO reuses each batch of samples for several epochs by optimising a clipped surrogate
of the probability ratio $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$:

$$
L^{\text{CLIP}}(\theta)=\hat{\mathbb{E}}_t\Big[\min\big(r_t(\theta)\hat A_t,\;\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\,\hat A_t\big)\Big],
\qquad
\hat A_t=\sum_{l\ge 0}(\gamma\lambda)^{l}\,\delta_{t+l},\quad \delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
$$

The full objective adds a value-function loss and an entropy bonus, $L^{\text{CLIP}}-c_1L^{\text{VF}}+c_2S$; the
advantage is truncated generalised advantage estimation and needs a learned value function $V$
[@schulman2017proximal]. For a language model the action is a token and the state is the prompt plus the tokens
emitted so far.

**Reward model from preferences (RLHF).** Human comparisons train a scalar reward model $r_\phi$ with the
pairwise logistic (Bradley–Terry) loss, where $y_w$ is preferred to $y_l$:

$$
\mathcal{L}(\phi)=-\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\Big]
$$

The policy is then optimised with PPO against $r_\phi$ with a per-token KL penalty from the supervised model
[@ouyang2022training].

**DPO.** Substituting the closed-form optimum into the Bradley–Terry model cancels $Z(x)$ and gives a loss on the
policy alone, with implicit reward $\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$:

$$
\mathcal{L}_{\text{DPO}}=-\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\big(\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)\big)\Big]
$$

Its gradient weights each pair by $\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))$, that is by how wrongly the
implicit reward currently orders the pair [@rafailov2023direct].

**IPO.** With $h_\pi(y,y',x)=\log\frac{\pi(y\mid x)\,\pi_{\text{ref}}(y'\mid x)}{\pi(y'\mid x)\,\pi_{\text{ref}}(y\mid x)}$,
IPO regresses the log-ratio gap to a finite target instead of pushing it through a sigmoid:

$$
\mathcal{L}_{\text{IPO}}=\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\big(h_\pi(y_w,y_l,x)-\tfrac{\tau^{-1}}{2}\big)^{2}\Big]
$$

It is the special case $\Psi=\text{identity}$ of a general objective
$\max_\pi \mathbb{E}[\Psi(p^{*}(y\succ y'\mid x))]-\tau\,\mathbb{D}_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})$, of which RLHF and DPO
are also special cases [@azar2023general].

**KTO.** With the same implicit reward $r_\theta=\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ and a reference
point $z_0=\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$ estimated on mismatched pairs without back-propagation, KTO needs
only a binary label per completion:

$$
\mathcal{L}_{\text{KTO}}=\mathbb{E}_{(x,y)\sim\mathcal{D}}\big[\lambda_y-v(x,y)\big],\qquad
v(x,y)=\begin{cases}\lambda_D\,\sigma\big(\beta(r_\theta(x,y)-z_0)\big)&y\ \text{desirable}\\[2pt]\lambda_U\,\sigma\big(\beta(z_0-r_\theta(x,y))\big)&y\ \text{undesirable}\end{cases}
$$

[@ethayarajh2024kto].

**GRPO.** For each question $q$, sample a group of $G$ outputs $o_1,\dots,o_G$ from $\pi_{\theta_{\text{old}}}$, score
them, and use the group statistics as the baseline, which removes PPO's value network:

$$
\mathcal{J}_{\text{GRPO}}(\theta)=\mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat A_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_{i,t}\big]-\beta\,\mathbb{D}_{\mathrm{KL}}[\pi_\theta\|\pi_{\text{ref}}]\Big\}\Bigg],
\qquad
\hat A_{i,t}=\frac{r_i-\operatorname{mean}(r_1..r_G)}{\operatorname{std}(r_1..r_G)}
$$

with $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})$; the KL term is added
to the loss, not subtracted from the reward [@shao2024deepseekmath]. Two consequences follow directly from the
formula: a group whose rewards are all equal has a zero numerator and contributes no policy gradient, and the
per-response factor $1/|o_i|$ makes the update depend on response length. **Dr. GRPO** removes both the
$1/|o_i|$ factor and the division by the standard deviation, leaving $\tilde A_{i,t}=r_i-\operatorname{mean}(r_1..r_G)$
[@liu2025understanding].

**One frame for all of them.** Every method above can be written as a weighted log-likelihood gradient,
$\nabla_\theta\mathcal{J}_{\mathcal{A}}=\mathbb{E}_{(q,o)\sim\mathcal{D}}\big[\frac{1}{|o|}\sum_t GC_{\mathcal{A}}(q,o,t,\pi_{rf})\,\nabla_\theta\log\pi_\theta(o_t\mid q,o_{<t})\big]$,
and differs in three choices: where the data comes from, what the reward function is, and how the algorithm turns
reward into the gradient coefficient $GC$ [@shao2024deepseekmath]. In that frame SFT has coefficient 1 on human
data; rejection-sampling fine-tuning (RFT) has coefficient 1 on correct samples of the SFT model and 0 on the
rest; online RFT does the same on samples of the current policy; GRPO uses a signed, reward-dependent coefficient
on samples of the current policy [@shao2024deepseekmath].

**On-policy and off-policy.** PPO and GRPO alternate between sampling from the current policy and a few epochs of
updates on those samples [@schulman2017proximal] [@shao2024deepseekmath]. DPO, IPO and KTO train on a fixed
dataset and never sample from the model during fine-tuning [@rafailov2023direct].

**Best-of-n and its KL.** Sampling $n$ completions from $\pi_{\text{init}}$ and keeping the one the reward model ranks
highest defines a policy whose divergence from the initial one has a closed form, which makes inference-time
selection and RL comparable on one axis, $d=\sqrt{\mathbb{D}_{\mathrm{KL}}(\pi\|\pi_{\text{init}})}$:

$$
\mathrm{KL}_{\text{bon}}=\log n-\frac{n-1}{n}
$$

[@gao2022scaling].

**Process and outcome reward models.** An outcome reward model (ORM) scores a whole solution; a process reward
model (PRM) scores each step, and the score of a solution is the probability that every step is correct, computed
as the product of the per-step probabilities [@lightman2023lets]. Used as an RL signal, process supervision gives
each token the sum of the normalised step rewards from its step onward [@shao2024deepseekmath].

**Verifiable rewards.** The reward can be a program instead of a model: check the boxed final answer of a
mathematics problem, or run test cases on generated code [@guo2025deepseek].

## Founding papers

| Key | What it established |
|---|---|
| [@schulman2017proximal] | The clipped surrogate. In the paper's own ablation on continuous-control tasks, clipping with $\epsilon=0.2$ scored 0.82 on a normalised scale against 0.74 for the best adaptive-KL setting and -0.39 with no clipping or penalty. |
| [@ouyang2022training] | The three-step RLHF pipeline: supervised fine-tuning on demonstrations, a reward model trained on rankings of $K=4$ to $9$ outputs per prompt, PPO against that reward model. About 13k SFT prompts, 33k reward-model prompts, 31k PPO prompts, a 6B reward model. Outputs of the 1.3B model were preferred by labelers to those of the 175B GPT-3. |
| [@bai2022constitutional] | RLAIF. A supervised phase (sample, self-critique, revise, fine-tune on revisions) then an RL phase in which a model, not a human, judges which of two samples is better; a preference model trained on those judgements is the reward. Human oversight is a written list of principles. |
| [@gao2022scaling] | Reward-model overoptimisation measured, not assumed: a fixed "gold" reward model stands in for humans, a proxy is trained on its labels, and gold score is tracked while the policy optimises the proxy. |
| [@rafailov2023direct] | RLHF as a classification loss with no reward model and no sampling, tested on models up to 6B parameters. |
| [@lightman2023lets] | Process supervision beats outcome supervision for reranking: selecting among 1,860 samples per problem from a fixed generator, the PRM solved 78.2% of a MATH test subset, the ORM 72.4%, majority voting 69.6%. Released PRM800K: 800K step labels over 75K solutions to 12K problems. |
| [@azar2023general] | The ΨPO family and IPO, with the argument that DPO's KL regularisation weakens as preferences become deterministic. |
| [@shao2024deepseekmath] | GRPO, and the unified gradient-coefficient view of SFT, RFT, DPO, PPO and GRPO. |

## Recent advances

**RL with rule-based rewards scales to reasoning.** DeepSeek-R1-Zero was trained with GRPO from a base model
using only an accuracy reward and a format reward, with no neural reward model; the first arXiv version reports
AIME 2024 pass@1 rising from 15.6% to 71.0% during RL, and 86.7% with majority voting [@guo2025deepseek]. The
authors give their reason for avoiding a learned reward: it "may suffer from reward hacking in the large-scale
reinforcement learning process" [@guo2025deepseek]. R1-Zero's outputs were hard to read and mixed languages, so
the released R1 uses four stages — cold-start SFT, reasoning-oriented RL, rejection sampling plus SFT, RL over all
scenarios — and adds a language-consistency reward that the authors report costs a little accuracy
[@guo2025deepseek].

**GRPO at its origin used a learned reward.** In the paper that introduced it, the reward was a neural reward
model trained from the 7B base model on rule-based correctness labels, with 64 samples per question, batch size
1024, learning rate 1e-6 and KL coefficient 0.04; GRPO raised the instruct model from 46.8% to 51.7% on MATH and
from 82.9% to 88.2% on GSM8K [@shao2024deepseekmath]. Its ablations found online sampling pulling ahead of offline
sampling late in training (online RFT over RFT), process supervision ahead of outcome supervision, and iterative
retraining of the reward model helping most in its first round [@shao2024deepseekmath].

**GRPO's normalisations are biases.** Dividing by $|o_i|$ penalises long incorrect responses less than short ones,
so the policy drifts toward longer wrong answers; dividing by the group standard deviation re-weights questions
by difficulty. Removing both (Dr. GRPO) keeps accuracy and improves token efficiency, and the authors report 43.3%
on AIME 2024 from a 7B base model after 27 hours on 8 A100 GPUs [@liu2025understanding]. The same paper lists
five open-source implementations that normalised the loss by response length at the time of writing
[@liu2025understanding]. TRL has since changed: its GRPO configuration exposes `dr_grpo`, `dapo` and `bnpo`
aggregation modes and defaults to `dapo`, which normalises by the number of active tokens in the accumulated
batch [@trl].

**Offline preference losses multiplied.** KTO matches or exceeds preference-based methods from 1B to 30B
parameters while using only binary labels, and its authors report matching DPO with up to 90% fewer desirable
examples [@ethayarajh2024kto]. TRL implements DPO with an `ipo` loss option and a separate KTO trainer [@trl].

**PPO re-examined.** A 2024 study found PPO ahead of DPO on every testbed it ran, from dialogue to code
generation, once three ingredients were in place: advantage normalisation, a large batch size, and an exponential
moving average update of the reference model. On APPS introductory problems its baseline PPO reached 18.0% pass@5
and the full recipe 44.4% [@xu2024is].

**Tooling.** verl lists PPO, GRPO, RLOO, REINFORCE++ and other recipes, function-based (verifiable) rewards,
multi-turn rollouts with tool calling, and scaling to a 671B-parameter model [@verl]. nano-aha-moment implements
R1-Zero-style training of a 3B model in one file on one 80 GB GPU, with no RL library [@nano-aha-moment].
verifiers is a library for writing environments used both for RL training and for evaluation [@verifiers].

**Tool-use and agentic training.** The only sources reviewed here are the two repositories above. The primary
literature on RL for multi-turn tool use and software-engineering agents was found during the search but not
opened, because of the paper bound. Everything about that topic is therefore an open question for this axis, not a
finding; `rl-tool-use-grpo-qwen05b` is the lab's first-hand probe.

## Competing approaches

| Method | Data it trains on | Sampling during training | Reward model | Critic | Source |
|---|---|---|---|---|---|
| RLHF with PPO | on-policy samples scored by $r_\phi$ | yes | learned from human rankings | yes (value function, initialised from the reward model) | [@ouyang2022training] |
| RLAIF | on-policy samples scored by a preference model | yes | learned from model-generated comparisons | as PPO | [@bai2022constitutional] |
| GRPO | groups of on-policy samples per prompt | yes | learned or rule-based | no (group mean) | [@shao2024deepseekmath] [@guo2025deepseek] |
| Dr. GRPO | as GRPO | yes | as GRPO | no | [@liu2025understanding] |
| DPO | fixed pairs (preferred, rejected) | no | none (implicit) | no | [@rafailov2023direct] |
| IPO | fixed pairs | no | none | no | [@azar2023general] |
| KTO | fixed completions with a binary label | no | none | no | [@ethayarajh2024kto] |
| Rejection-sampling fine-tuning | correct samples of the SFT model (offline) or of the current policy (online) | once, or every step | rule-based check | no | [@shao2024deepseekmath] |
| Best-of-n at inference | nothing; $n$ samples per query at test time | n/a | any scorer | no | [@gao2022scaling] |

**When can DPO replace PPO?** The two sides, as published:

- For: DPO matched or exceeded PPO-based RLHF on sentiment control, summarisation and single-turn dialogue, with
  no sampling and little tuning [@rafailov2023direct].
- Against: the set of PPO solutions is a strict subset of DPO's, so DPO can reach policies that put mass on
  responses the preference data never covered; DPO's performance depends on the shift between what the model
  generates and what the preference dataset contains; iterating DPO on fresh samples recovered safety but not code
  performance [@xu2024is].
- A reading consistent with both, **not established by either paper**: DPO is adequate when the preference data
  was sampled from the reference policy itself and the task is graded by preference, and it degrades as the
  policy's own samples leave the data's coverage. `rl-dpo-ipo-kto-vs-grpo` tests the mechanism at small scale.

**DPO, IPO or KTO?** With deterministic preferences ($p^{*}(y\succ y')=1$) the Bradley–Terry reward gap must grow
without bound, so the DPO optimum sends $\pi(y')$ to 0 whatever the regularisation strength; IPO's squared loss
has a finite target [@azar2023general]. KTO's authors state that DPO should work better when preference data has
little noise and little intransitivity, and KTO when feedback is binary or imbalanced [@ethayarajh2024kto]. A
verifier produces exactly the deterministic, binary case, so this lab's tasks sit where the three methods are
predicted to differ.

**Reward model or verifier? Process or outcome?** The evidence does not point one way. As a reranker of a fixed
generator, a PRM beat an ORM [@lightman2023lets]. As an RL signal from a learned reward model, process supervision
beat outcome supervision [@shao2024deepseekmath]. At larger scale, the R1 authors report that a model-based PRM
"inevitably leads to reward hacking", that fine-grained steps are hard to define in general reasoning, and that
they used rule-based outcome rewards instead [@guo2025deepseek]. The three results differ in what the reward
model is used for and at what scale, so they are not direct contradictions.

**Train, or select at inference?** Best-of-n decouples reward-model quality from the optimiser but costs $n$
samples for every query at test time [@rafailov2023direct]. It is also the cleaner baseline for a reward model:
at a given KL from the initial policy it shows what the reward model alone buys [@gao2022scaling].

## Known limits and controversies

- **Reward hacking is measurable, and more optimisation is not monotonically better.** Against a proxy reward
  model, gold reward follows $R_{\text{bon}}(d)=d(\alpha_{\text{bon}}-\beta_{\text{bon}}d)$ for best-of-n and
  $R_{\text{RL}}(d)=d(\alpha_{\text{RL}}-\beta_{\text{RL}}\log d)$ for RL, both of which rise and then fall; the
  coefficients vary smoothly with reward-model size [@gao2022scaling]. Below about 2,000 comparisons the proxy
  barely beat chance [@gao2022scaling]. These fits come from GPT-3-family policies of 1.2B and 6B parameters and
  a synthetic gold model, not from human labels [@gao2022scaling].
- **A KL penalty is not a cure.** In the same study, raising the KL penalty coefficient behaved like early
  stopping: it did not move the gold-reward-versus-KL frontier [@gao2022scaling].
- **PPO for language models is fragile without specific ingredients.** The spread between baseline and tuned PPO
  on APPS (18.0% to 44.4% pass@5) is larger than most method-versus-method gaps in this literature [@xu2024is].
  RLHF with PPO also regressed on public NLP datasets until pretraining gradients were mixed back in
  [@ouyang2022training].
- **IPO's evidence is thin.** The paper's experiments are bandit problems with three actions; the authors leave
  language-model experiments to future work [@azar2023general].
- **RL gains are confounded by the base model and the prompt template.** Base models, DeepSeek-V3-Base included,
  already exhibit the "Aha moment" attributed to RL, and Qwen2.5 base models answer best with no prompt template
  at all, which the authors read as a pretraining bias [@liu2025understanding]. A before/after comparison that
  changes the template is not a measurement of RL.
- **GRPO's published form and its implementations disagree.** The objective in the first arXiv version of the R1
  paper is written at the response level, without the $1/|o_i|$ token average of the original
  [@guo2025deepseek] [@shao2024deepseekmath],
  and library defaults have moved since [@trl]. A result labelled "GRPO" is not reproducible without the
  aggregation mode.
- **RLAIF moves the trust problem into the judge.** The judge is a model applying written principles
  [@bai2022constitutional]; how far its errors are amplified by RL is the overoptimisation question above, and
  was not measured for that setup in the sources reviewed here. Open question.
- **Open question: are verifiable rewards themselves safe from hacking?** A unit-test or answer-match reward is
  exact only relative to its checker. No source in this review measures how often policies exploit weak checkers.
- **Open question: how to stabilise GRPO beyond the normalisation fix.** TRL's documentation attributes an
  asymmetric clip (upper bound 0.28) and a token-level loss aggregation to the DAPO paper [@trl]; that paper is
  not in `papers.toml` and its claims are not relied on here.
- **Open question: how large are real post-training gains once seeds and baselines are controlled?** The sources
  here give two partial answers — compare against best-of-n at matched KL [@gao2022scaling], and hold the
  template and base model fixed [@liu2025understanding]. Neither quantifies seed variance.

Found and resolved on arXiv but left out by the 12-paper bound, so not cited: DAPO (arXiv:2503.14476) and
"A Sober Look at Progress in Language Model Reasoning" (arXiv:2504.07086). Both should be added through
`add-reference` before their claims are used.

## Experiments

Six experiments are specified in `backlog.toml`. Five run the lab's 854,272-parameter byte-level GPT on tasks
whose reward is an exact program (addition, sorting, bracket completion); one needs a pretrained open-weight
model. Each demonstrates a mechanism; none is evidence about frontier-scale behaviour, and each entry says so in
`does_not_show`.

| Id | Question it answers | Derived from |
|---|---|---|
| `rl-grpo-vs-rft-verifiable` | Does a signed, on-policy gradient beat filtering correct samples, at the same sample budget? Builds the shared environment and pipeline. | [@shao2024deepseekmath] |
| `rl-dpo-ipo-kto-vs-grpo` | When can offline preference losses replace on-policy RL, and does DPO diverge under deterministic preferences? | [@xu2024is] [@azar2023general] [@ethayarajh2024kto] |
| `rl-grpo-normalisation-ablation` | Does length normalisation inflate incorrect responses? | [@liu2025understanding] |
| `rl-proxy-reward-overoptimisation` | How does gold reward move when a learned proxy is optimised, by RL and by best-of-n? | [@gao2022scaling] |
| `rl-process-vs-outcome-reward` | Does a per-step reward speed up learning as chains get longer, when the step scorer is exact? | [@lightman2023lets] [@shao2024deepseekmath] |
| `rl-tool-use-grpo-qwen05b` | Can a binary outcome reward teach a small pretrained model to call a tool? | [@guo2025deepseek] |

Shared protocol, fixed before any run: the SFT checkpoint is deliberately stopped early so that RL has headroom;
every arm of an experiment gets the same number of sampled sequences; evaluation is greedy decoding on a
held-out set generated from a different seed; every result is reported over at least 3 seeds (2 for the
pretrained-model experiment) with the range, never a single run; the prompt format is identical before and after
RL. The first experiment delivers the two things the brief asks for: the pipeline (environment, verifier, sampler,
losses) and the same-budget comparison.

## Reference implementations

- **For reading:** nano-aha-moment — the whole loop (sampling, reward, GRPO loss, update) in one file. It targets
  CUDA and a 3B model, so it is a reference to port, not to run here [@nano-aha-moment].
- **For comparing losses on one model:** TRL — `SFTTrainer`, `DPOTrainer` (losses `sigmoid`, `ipo` and others),
  `KTOTrainer`, `RLOOTrainer`, `GRPOTrainer` with explicit loss-aggregation modes [@trl]. Whether its GRPO trainer
  runs on MPS was not tested.
- **For scale:** verl — the framework to read before any multi-GPU run: decoupled rollout and training, vLLM or
  SGLang generation, FSDP or Megatron training [@verl].
- **For environments:** verifiers — environment and reward interfaces for single-turn, multi-turn and tool-using
  tasks [@verifiers].

The lab's own model (`src/llmlab/models/gpt.py`) has a forward pass only: no sampling method and no key-value
cache. Sampling is therefore a prerequisite core change for every experiment here, and the envelopes below assume
the slow, cache-free version.

## Metrics

| Metric | Definition | Why |
|---|---|---|
| Held-out exact-match (pass@1) | fraction of unseen prompts whose greedy completion the verifier accepts | the outcome; reported with seed range |
| maj@k and best-of-n accuracy | accuracy of majority vote or reward-model selection over $k$ or $n$ samples | separates what training bought from what sampling buys [@guo2025deepseek] [@lightman2023lets] |
| Gold versus proxy reward | verifier accuracy plotted against the learned reward the policy is optimising | the direct measure of reward hacking [@gao2022scaling] |
| $d=\sqrt{\mathrm{KL}(\pi\Vert\pi_{\text{init}})}$ | estimated on policy samples; closed form for best-of-n | common axis for comparing RL and selection [@gao2022scaling] |
| Response length by correctness | mean length of accepted and of rejected completions over training | detects the length bias [@liu2025understanding] |
| Zero-signal group rate | share of GRPO groups whose rewards are all equal | those groups yield no gradient (see Foundations); measures wasted sampling |
| Sample efficiency | sampled sequences needed to reach a fixed accuracy | the budget every arm is equalised on |
| Implicit-reward margin | mean $\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)$ for DPO-family runs | detects the unbounded growth IPO predicts for DPO [@azar2023general] |
| Equal-token SFT control | accuracy of continued SFT on gold answers for the same gradient tokens | says whether RL added anything a supervised label would not |

A post-training gain is reported only as a difference against the same checkpoint evaluated with the same prompt,
decoding and seeds. Gains measured on a from-scratch model with an exact verifier are upper bounds on how clean the
signal can be, not estimates of gains on pretrained models.

## Skills required

- Policy-gradient mathematics: score-function estimator, baselines and variance, importance ratios, clipping,
  generalised advantage estimation [@schulman2017proximal].
- Preference models: Bradley–Terry likelihood, the derivation that removes the partition function, and what
  breaks when preferences are deterministic [@rafailov2023direct] [@azar2023general].
- Systems: batched autoregressive sampling with stored log-probabilities, key-value caching, keeping the
  sampling policy and the trained policy in sync; at larger tiers, a separate inference server for rollouts
  [@verl].
- Environment and verifier design: writing a checker that cannot be satisfied by a wrong answer, and a held-out
  split that a memorising policy fails.
- Experimental statistics: seeds, intervals, paired comparisons, and the discipline of equal budgets across arms.
- Reward-model training and evaluation against a gold signal [@gao2022scaling].

## Compute and cost

All numbers in this section and in `backlog.toml` are **estimates**. One number is measured: the lab's
854,272-parameter model trains at 468,296 tokens/s on this machine (M5 Max, MPS; `experiments/core-byte-gpt-smoke/results.json`,
batch of 64 × 256 tokens). Everything else is arithmetic on top of it, with these stated assumptions:

1. A token position costs the same in sampling as in training. (Sampling is forward-only and should be cheaper;
   this is deliberately pessimistic.)
2. Sampling has no key-value cache, so producing token $t$ re-reads the whole prefix. A sequence with a
   $p$-byte prompt and $g$ generated bytes costs $g\,p+g(g-1)/2$ positions.
3. Throughput for short sequences in large batches equals the measured figure. Unmeasured; a ×1.5 margin on wall
   clock covers this, evaluation passes and per-call overhead.

`tokens` in `backlog.toml` counts model token positions processed, sampling re-reads included.

| Quantity | Arithmetic | Result |
|---|---|---|
| Short sequence, sampling | $p=16,\ g=32$: $32\cdot16+32\cdot31/2$ | 1,008 positions |
| Short sequence, training | $16+32$ | 48 positions |
| Long (scratchpad) sequence, sampling | $p=16,\ g=96$: $96\cdot16+96\cdot95/2$ | 6,096 positions |
| Long sequence, training | $16+96$ | 112 positions |
| One short RL run | 500 steps × 1,024 sequences × (1,008 + 48) | 540,672,000 positions ≈ 1,155 s |
| One long RL run | 500 steps × 256 sequences × (6,096 + 112) | 794,624,000 positions ≈ 1,697 s |
| SFT starting checkpoint | 1,000 steps × 64 × 256 | 16,384,000 tokens ≈ 35 s |

| Experiment | Runs | Positions | Raw hours | With ×1.5 margin |
|---|---|---|---|---|
| `rl-grpo-vs-rft-verifiable` | 3 seeds × (GRPO, online RFT, offline RFT, SFT control) | 4.99 × 10⁹ | 2.96 | 4.4 |
| `rl-dpo-ipo-kto-vs-grpo` | 3 seeds × (one shared offline pool, 3 offline losses, iterated DPO, GRPO) | 5.36 × 10⁹ | 3.18 | 4.8 |
| `rl-grpo-normalisation-ablation` | 3 seeds × 4 cells, long format | 9.58 × 10⁹ | 5.69 | 8.5 |
| `rl-proxy-reward-overoptimisation` | 3 seeds × 4 reward-model sizes under GRPO, plus one best-of-256 pool per seed | 7.35 × 10⁹ | 4.36 | 6.5 |
| `rl-process-vs-outcome-reward` | 3 seeds × 2 operand lengths × 2 rewards, long format | 9.63 × 10⁹ | 5.71 | 8.6 |
| Tier-0 total, small model | | 3.69 × 10¹⁰ | 21.9 | 32.8 |

Cost is 0 USD (owned hardware; electricity not counted). The 2 GB memory figure is a bound chosen with a wide
margin for a 0.85 M-parameter model, not a measurement. A key-value cache would cut sampling positions by
$1{,}008/32\approx 31$ times for short sequences and $6{,}096/96\approx 63$ times for long ones, and a whole RL
run by about 11 times in the short format ($1{,}056/96$) and 28 times in the long one ($6{,}208/224$). That makes
it the highest-value core change for this axis, and throughput should be re-measured once it exists.

**Pretrained-model experiment (`rl-tool-use-grpo-qwen05b`).** Qwen2.5-0.5B-Instruct has 494,032,768 parameters
and an Apache-2.0 licence according to its model card. No throughput for a model of that size has been measured
on this machine.

- Positions: 150 steps × 64 episodes × (128 prompt + 256 generated) = 3,686,400 for sampling with a cache, the same
  again for the training pass, so 7,372,800 per run; 2 arms × 2 seeds → 29,491,200.
- Wall clock, **assumption**: 200 generated tokens/s summed over a batch of 64. Generation is
  150 × 64 × 256 = 2,457,600 tokens → 3.41 h; the training pass is assumed to cost no more than generation → 6.83 h
  per run, 27.3 h for 4 runs.
- Memory: weights in 32-bit floats 1.98 GB, plus two AdamW moment buffers → 5.93 GB; activations for a micro-batch
  of 8 sequences are estimated, not measured; 16 GB is the bound.
- Gate: a 10-minute throughput probe runs first. Below 200 generated tokens/s the experiment stops and moves to
  tier 1; the envelope is not stretched.

**Larger tiers, from published figures only.**

| Tier | Reference point | Source | Cost arithmetic |
|---|---|---|---|
| 1 | 3B model, full-parameter GRPO on one 80 GB GPU | [@nano-aha-moment] | duration not stated in the README read for this review |
| 2 | 7B model, Dr. GRPO, 27 hours on 8 A100 | [@liu2025understanding] | 8 × 27 = 216 GPU-hours; at an **assumed** 1.50 USD per A100-hour (an assumption, not a sourced price) ≈ 324 USD |
| 3 | 175B model: 4.9 petaflop/s-days for SFT and 60 for PPO, against 3,640 for pretraining | [@ouyang2022training] | RL post-training was about 1.6% of that model's pretraining compute (60 / 3,640) |
| 3 | R1-scale reasoning RL | [@guo2025deepseek] | compute not found in the version read; open |

The 1.6% figure is one 2022 data point for preference-based RLHF. It says nothing about the cost of
reasoning-oriented RL, where each sample is thousands of tokens long.
