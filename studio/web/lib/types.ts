import type { SideName } from "./replay";

export type StepName = "write" | "check" | "approve" | "price" | "train" | "export" | "score" | "compare" | "propose";
export type StepStatus = "todo" | "running" | "waiting" | "done" | "skipped" | "failed" | "stopped";
export type PipelineStatus = "running" | "waiting" | "stopped" | "failed" | "done";
export type Writer = "claude" | "stand-in";
export type Baseline = "original" | "prompt" | "grammar" | "examples" | "thinking";
export type Variant = Baseline | "trained" | "reference";
export type Machine = "mac" | "L4" | "A10" | "L40S" | "A100-40GB" | "A100-80GB" | "H100" | "H200";
export type Region = "any" | "us" | "eu";
export type Metrics = Record<string, number>;

export type Keep = "lowest_validation_loss" | "last_step";
export type MethodId = "lora" | "loraplus" | "dora" | "qlora" | "full";
export type Settings = {
  method: MethodId; epochs: number; learning_rate: number; lora_rank: number; batch_size: number; noise: number; seed: number; gpu: Machine; keep: Keep;
  /** Checks without progress before it stops, checks in all, and the minutes it may take. 0 is off for the first and the last. */
  patience: number; checks: number; most_minutes: number;
  /** The studio takes the card at Modal, and `gpu` names it. */
  auto_card: boolean;
  /** What is rented at Modal beside the graphics card. This Mac ignores it. */
  region: Region; cores: number; memory_gb: number;
};
/** A setting that a page names. The automatic card shows as the machine. */
export type Setting = Exclude<keyof Settings, "auto_card">;
export type Method = { id: MethodId; name: string; line: string; uses_rank: boolean; learning_rate: number };
/** `measured` and `memory_measured` are true when a real run of the same kind gave the figure. */
export type Estimate = {
  gpu: Machine; method: MethodId; expected_usd: number; worst_usd: number; expected_seconds: number; measured: boolean; memory_gb: number; memory_measured: boolean; lacks_memory: string; fits: boolean;
  most_seconds: number; usd_per_minute: number;
  /** The card that the studio would take for this method. */
  automatic: boolean;
};
/** `lora` is what LoRA trains in a part for each unit of rank, and `dora` what DoRA adds to it. */
type Part = { parameters: number; lora: number; dora: number };
export type Architecture = InsideBlocks & {
  heads: number; key_value_heads: number; width: number; feed_forward: number; context: number; vocabulary: number; parameters: number; gb: number;
  parts: Record<"vocabulary" | "attention" | "convolution" | "feed_forward" | "norms", Part>; running_gb: number; running_tokens: number;
};
export type Model = {
  id: string; name: string; parameters: string; download_gb: number; licence: string; licence_note: string; note: string;
  tried: boolean; sources: string[]; checked_on: string; estimates: Estimate[];
  /** Nothing for a model whose build the studio doesn't know. */
  architecture: Architecture | null;
};
export type TestInfo = { id: string; name: string; note: string; caution: string; questions: number };
export type Project = {
  /** `own` is false for the examples that come with the studio. `is_goal` marks those with a public test and what close models reached on it. */
  id: string; name: string; goal: string; own: boolean; is_goal: boolean; form: string; judged: boolean; ruled: boolean; judge_check: JudgeCheck | null; judge_refusal: string; stays_here: boolean; writable: boolean; source: Origin; suggested_benchmarks: string[]; game: GameOfCase | null; variants: Record<Variant, string>; tests: TestInfo[]; main_test: string; judge: string; default_examples: number; message_chars: number;
  metrics: Record<string, string>; main_metric: string; topics: Record<string, string>; approved: Record<Writer, number>;
  /** Examples not approved yet, and those that come with the use case. */
  waiting: Record<Writer, number>; starters: number;
};
export type GameEntry = { id: string; name: string; goal: string };
export type GameScore = { won: number; of: number; low: number; high: number };
type BySide<T> = Record<SideName, T | null>;
export type GameVersion = {
  state: "here" | "offered" | "absent"; path: string | null; added_at: string | null; file_bytes: number; trained_on: string; steps: number; kept_step: number;
  general_questions: number; general_before: number; general_after: number; general_low: number; general_high: number;
};
type GameGap = { better: number; worse: number; gain: number; low: number; high: number; certain: boolean };
export type GameResult = GameEntry & {
  note: string; use_case: string | null; amounts: number[]; model: string; model_name: string; benchmark: { name: string; link: string; licence: string; revision: string };
  games: number; scores: BySide<GameScore>; each_seconds: BySide<number>; versus: { better: number; worse: number; low: number; high: number } | null;
  /** How many games are done while a model plays them, or nothing. */
  playing: number | null;
  depths: ({ depth: number } & BySide<GameScore>)[];
  guesses: { lost: number; lost_after_a_guess: number; won: number; won_after_a_guess: number } | null;
  list: ({ id: string; depth: number } & BySide<boolean>)[];
  first: { won: string | null; lost: string | null }; training: { seed: number; games: number }; version: GameVersion;
  /** What the studio reached when it trained the model itself, on other games than those above. */
  through: {
    trained_on: string; games: number; passes: number; needed: number; scores: Record<"original" | "trained" | "outside", GameScore>;
    against_original: GameGap; against_outside: GameGap; deepest: { depth: number } & GameScore;
  } | null;
};
export type Lesson = { number: number; depth: number; turns: number; items: number };
export type PipelineSummary = {
  id: string; project: string; trainer: "fake" | "real"; writer: Writer; status: PipelineStatus; reason: string;
  loop: number; max_loops: number; created_at: string; model: string; method: MethodId; score: number | null; at: StepName | null;
  /** What it waits for before its next step, or nothing. */
  held_by: string;
  /** The comparison it belongs to, and its version once it has one. */
  group: string | null; version: number | null;
};
export type Studio = {
  trainer: "fake" | "real";
  /** A copy of the data, where Claude and Modal are closed. */
  preview: boolean; training_off: string;
  trouble: string;
  benchmark_names: Record<string, string>;
  steps: { name: StepName; title: string; place: "claude" | "mac" | "you" | "gpu"; waits_for_you: boolean }[];
  projects: Project[];
  /** Use cases where the model plays a game, turn after turn. They come with the studio and have their own pages. */
  games: GameEntry[];
  models: Model[];
  gpus: { id: Machine; name: string; place: "mac" | "modal"; memory_gb: number; batch_size: number; tried: boolean }[];
  methods: Method[];
  starting_settings: Settings;
  default_model: string;
  claude_models: string[];
  writer: Writer;
  budget: { limit_usd: number; spent_usd: number; held_usd: number; estimated_usd: number };
  claude: { closed: string; limit_usd: number; spent_usd: number; left_usd: number; ask_usd: Record<string, number>; question_chars: number; looks: number; calls: number };
  limits: {
    max_loops: number; side_by_side: number; card_minutes: number; min_train_examples: number; max_new_examples: number; examples_per_call: number; claude_turns: number;
    claude_seconds: number; claude_write_usd: Record<string, number>; claude_read_usd: Record<string, number>; proposals: number;
  };
  prices: { checked_on: string; source: string; budget_page: string };
  pipelines: PipelineSummary[];
};

export type Job = {
  kind: "train" | "export" | "score" | "benchmark" | "games"; gpu: Machine; expected_seconds: number; slowest_seconds?: number; expected_usd: number; max_seconds: number; worst_usd: number;
};
export type Side = "first" | "last";
/** Right, asked, and the 95% range of the share. */
export type InsideScore = [right: number, of: number, low: number, high: number];
export type InsideMark = { right: boolean | null; note: string } | null;
export type InsidePlace = { blocks: number; scores: Record<string, InsideScore>; answers: { text: string; mark: InsideMark }[] };
export type InsideLook = { name: string; title: string; short: string; knows: boolean };
export type InsideGroup = { id: string; name: string; looks: InsideLook[]; questions: string; silent: string };
export type BlockKind = "conv" | "sliding_attention" | "full_attention";
export type InsideBlocks = { kinds: BlockKind[]; window: number | null; conv: number | null };
export type InsideShown = { question: string; history?: { role: string; content: string }[]; speaker?: Speaker; reference: string; pieces: string[] | null; prompt_tokens: number | null };
export type Inside = {
  version: number; model: string; status: "none" | "waiting" | "running" | "stopped" | "done"; reason: string; cannot: string; seconds_left: number | null;
  estimate: { seconds: number; memory_gb: number; measured: boolean }; blocks: InsideBlocks | null;
  looks: { groups: InsideGroup[]; known: string; agreed: string[]; things: string; no_sign: string; written: string; generous: string } | null;
  messages: number; of_messages: number; points_done: number; points_total: number | null; shown: InsideShown[]; lines: Record<Side, InsidePlace[]> | null;
  /** For each score, from the original to the whole version: 1 rose, -1 fell, 0 could be chance. */
  moved: Record<string, -1 | 0 | 1> | null;
  twins: ({ version: number } & Record<Side, Pick<InsidePlace, "blocks" | "scores">[]>)[];
  /** What a separate study of exactly this version found. The studio can't measure it by itself. */
  study: { single_block: boolean; without_instruction: boolean; alone: { blocks: number; seed: number; kept: InsideScore; only: InsideScore } | null } | null;
};
export type Proposal = {
  diagnosis: string; action: "run" | "stop"; reason: string; expected_gain: string; settings: Settings; previous: Settings;
  new_examples: number; focus: string; expected_usd: number; worst_usd: number; model: string;
};
export type Place = {
  gpu: Machine; name: string; settings: Settings; train_seconds: number; expected_seconds: number; slowest_seconds?: number; expected_usd: number;
  worst_usd: number; measured: boolean; memory_gb: number; memory_measured: boolean; refusal: string; lacks_memory: string;
};
export type Plan = {
  jobs: Job[]; places: Place[]; expected_usd: number; worst_usd: number; expected_seconds: number; slowest_seconds?: number; train_seconds: number;
  /** Where it should end when its time is limited, and the step of the checkpoint it goes on from. */
  reaches_step?: number; goes_on_from?: number;
  /** The highest price that was approved, when it rose before anything was sent. */
  no_longer_usd?: number;
  total_steps: number; seconds_per_step: number; measured: boolean; settings: Settings; budget_usd: number; spent_usd: number;
  allowed: boolean; refusal: string; proposal?: Proposal | null; approved_usd?: number;
  /** The most passes that end in time, when the ones asked for don't. */
  passes_that_fit?: number;
  /** The price of several versions at once, while the page asks for it. */
  together?: PlanTogether;
};
/** One version of a comparison: what sets it apart from the others. */
export type OneOf = { method: MethodId; learning_rate: number };
export type PlanTogether = Pick<Plan, "settings" | "expected_usd" | "worst_usd" | "expected_seconds" | "train_seconds" | "budget_usd" | "spent_usd" | "allowed" | "refusal" | "no_longer_usd"> & {
  versions: Omit<Plan, "places">[];
  /** The number that the first of them will take. */
  first_version: number;
  /** The work on this Mac once they are all trained. */
  after_seconds: number; slowest_after_seconds?: number;
};

export type Versus = { better: number; worse: number; same: number; gain: number; low: number; high: number; detectable: number; certain: boolean };
/** A trained model against the best baseline, and against the best one that does not think first. */
export type Verdict = { best: Baseline; versus: Versus; fast: Baseline; versus_fast: Versus; chosen_on: "aside" | "test"; messages?: number; least_to_show: number | null; less_right: string };
export type Comparison = { loops: { loop: number; score: number }[]; best_loop: number };

export type Step = {
  corrections?: string[]; loop: number; name: StepName; status: StepStatus; attempts: number; error: string; started_at: string | null; ended_at: string | null;
  seconds: number; inputs: Record<string, unknown>; outputs: Record<string, unknown>; cost: { gpu_usd: number; claude_usd: number } | null;
};
export type Pipeline = Omit<PipelineSummary, "model" | "method" | "score" | "at" | "version"> & {
  /** Whether it is the version kept from its comparison. */
  kept: boolean;
  next_version: { claude_usd: number; new_examples: number; refusal: string } | null;
  config: { model: string; writer_model: string; pilot_model: string; claude_ceiling_usd: number; score_tests: boolean; benchmarks: string[]; settings: Settings; side_by_side?: OneOf[];
    /** The version whose mistakes this run learns from. */
    mistakes?: { pipeline_id: string; loop: number; version: number; train_job: string } };
  steps: Step[]; last_seq: number; gpu_unconfirmed: boolean;
};

export type Metric = {
  step: number; total: number; loss: number; validation_loss?: number; tokens_per_second: number; gpu_percent: number | null;
  memory_gb: number; memory_total_gb: number; elapsed: number; usd: number;
};
export type Payloads = {
  metric: Metric;
  sample: { step: number; items: { question: string; answer: string }[]; elapsed: number; usd: number };
  /** Saved, so that a stopped training goes on from this step. */
  checkpoint: { step: number; bytes?: number; kept_bytes?: number; elapsed: number; usd: number };
  resumed: { step: number; elapsed: number; usd: number };
  /** Modal took its machine back and started the job again on another one. */
  moved: { elapsed: number; usd: number };
  log: { line: string; elapsed?: number; usd?: number };
  phase: { name: string; elapsed?: number; usd?: number };
  progress: { done: number; total: number; won?: number; latest?: { question: string; answer: string }[]; model?: string };
  connection: { online: boolean; detail: string };
  step: { status: StepStatus | "loop"; error?: string };
};
export type RunEvent = {
  [K in keyof Payloads]: { seq: number; loop: number; step: StepName; type: K; payload: Payloads[K]; at: string };
}[keyof Payloads];

export type Example = {
  id: number; source: string; batch_id: string; question: string; history: { role: string; content: string }[]; learned?: number[]; speaker?: Speaker; answer: string; meaning: string; language: string; topic: string;
  status: "pending" | "approved" | "rejected"; approved_by: "" | "person" | "checks"; problems: string[]; edited: boolean;
};
export type Batch = {
  id: string; writer: string; model: string; prompt: string; calls: number; received: number; cost_usd: number; created_at: string;
};

/** Where the scores of a trained version are. */
export type Scoring = "scored" | "scored aside" | "scoring" | "not scored";
/** A score on the messages kept aside from training. It is never a score on a test. */
export type OnAside = { score: number; low: number; high: number; questions: number; weak: string[] };
export type Version = {
  version: number; pipeline_id: string; loop: number; trained_at: string; model: string; settings: Settings; machine: string;
  data: { version: number; train: number; validation: number; approved_by_person: number }; train_job: string; training_seconds: number;
  /** The version it learned from, mistakes included. */
  goes_on_from: number | null;
  lost: Lost | null; loss: number; validation_loss: number; kept_step: number; steps: number; ending: string; bytes: number | null; path: string | null; on_this_mac: boolean; weights_here: boolean; weights_bytes: number; prompt_in_file: string | null; file_problem: string; state: Scoring; gpu_usd: number; claude_usd: number;
  peak_memory_gb: number | null; aside: OnAside | null;
};
export type MeasuredVersion = Version & { score: number; low: number; high: number; gaps: Record<string, Versus> };
export type Versions = {
  on: string; name: string; questions: number; data_version: number | null; data_versions: number[]; waiting: number[]; versions: MeasuredVersion[]; methods: MethodScore[];
};
/** One group of settings trained with several seeds. */
export type MethodScore = {
  settings: Settings; usual: boolean; versions: number[]; score: number; low: number; high: number; training_seconds: number; peak_memory_gb: number | null; against: Versus | null;
};
export type Measured = { key: string; metrics: Metrics; low: number; high: number; seconds: number; timed: string; about: boolean; judge: string; measured_at: string; wrong: number; cut: Cut; filled: number | null; stopped: number; thoughts_cut: number | null; length: number };
/** Answers stopped by the length limit, told once there are more than a few. The server writes the sentence. */
export type Cut = { count: number; said: string } | null;
/** What a version surely lost outside its use case, decided by the server. Null when nothing is sure. */
export type Lost = { ids: string[]; said: string; fell: string };
export type SideRun = {
  id: string; version: number; method: MethodId; status: PipelineStatus; at: StepName | ""; training: boolean; error: string; step: number; total: number; kept_step: number | null;
  checks: [number, number][]; curve: Metric[]; samples: Payloads["sample"][]; phase: string; progress: { done?: number; total?: number }; seconds_left: number | null; seconds: number;
  usd: number; most_usd: number; approved_usd: number; expected_usd: number; expected_seconds: number; gpu_unconfirmed: boolean; log: string[];
  /** They come with the verdict, never before. */
  scores?: OnAside | null; lost?: Lost | null;
};
/** Decided once, by the server, on the messages kept aside. */
export type SideVerdict = {
  /** Whole games compare these versions, and only the one that is kept plays them. */
  games_decide?: boolean;
  kind: "keep" | "close" | "lost" | "alone" | "none"; pick: string | null; gaps: Record<string, Record<string, Versus>>;
  best?: string; rival?: string; close?: boolean; cheapest?: boolean; reason?: "cheapest" | "higher" | "equal" | "sound"; checks?: number; flattery?: number;
};
export type SideBySide = { id: string; project: string; model: string; gpu: Machine; runs: SideRun[]; left_alone: string | null; verdict: SideVerdict | null; kept: string | null };
/** What a version won in the whole games that compare a use case made from games. `said` holds the whole sentence. */
export type GamesPlayed = { played: false; said: string } | { played: true; said: string; won: number; original: number; of: number; certain: boolean; score: number; low: number; high: number };
export type GameOfCase = { id: string; name: string; games: number };
export type BenchmarkLine = {
  games: GamesPlayed | null;
  kind: Variant; label: string; model: string; bytes: number | null; train_job: string; tests: Record<string, Measured>; verdicts: Record<string, Verdict>; so_far: Record<string, string>; changed: Record<string, string>; general: number | null; general_range: [number, number] | null; general_old: boolean; general_gap: { gain: number; certain: boolean } | null; lost?: Lost | null;
  outside?: { id: string; name: string; once: boolean; before: number; after: number; gap: { gain: number; low: number; high: number; certain: boolean }; ranges: [[number, number], [number, number]] }[];
  version?: number; pipeline_id?: string; loop?: number; gpu_usd?: number; claude_usd?: number; examples?: number; data_version?: number;
  machine?: string; training_seconds?: number; kept_step?: number; steps?: number; state?: Scoring;
  settings?: Settings; peak_memory_gb?: number | null; aside?: OnAside | null; flattered?: string;
};
/** The prompts of an original model that its first version still has to be compared with. */
export type OtherPrompts = { status: "waiting" | "running" | "stopped" | "done"; reason: string; phase: string; way: string; left: string[]; ways: number; time: Span | null; stage: "aside" | "test" | ""; messages: number; chosen_on: "aside" | "test" | ""; cannot: string };
export type Recipe = { system: string; examples: [string, string][]; forced: boolean; thinking_tokens: number };
/** The cut answers of a use case, asked again with a longer limit. `cut` counts those of the test, and `gone` names the versions whose model file isn't here any more. */
export type Longer =
  | { status: "none" | "waiting" | "running" | "stopped"; reason: string; phase: string; from: number; to: number; cut: number; aside: number; gone: string[]; seconds: number }
  | { status: "done"; from: number; to: number; at: string; gone: string[]; changes: { label: string; model: string; test: string; before: number; after: number; cut_before: number; cut_after: number }[] };
export type Benchmark = {
  longer: Longer | null;
  /** Where the use case stops an answer. */
  answer_tokens: number;
  /** Why the set-up that thinks isn't tried, or nothing. */
  left_out: string;
  others: Record<string, OtherPrompts>;
  models: { id: string; name: string }[];
  lost_with: Partial<Record<MethodId, string>>;
  game: GameOfCase | null;
  main_metric: string; main_test: string; metrics: Record<string, string>; columns: string[]; rule: string; correction: string; judge: string; tests: TestInfo[];
  prompts: Record<Baseline, Recipe>; general: { name: string; note: string; questions: number; guessing: number; once: boolean; unseen: string }; lines: BenchmarkLine[];
};
export type GradedAnswer = {
  question: string; history: { role: string; content: string }[]; speaker?: Speaker; answer: string; finished: boolean; meaning: number | null; passed: boolean;
  why: string[]; share: number; result: "right" | "half" | "wrong"; reason: string; test_meaning: string; test_cat: string; test_lang: string; test_reference: string;
};
export type Measurement = {
  key: string; model: string; variant: Variant; label: string; test: string; judge: string; metrics: Metrics; seconds: number;
  pipeline_id: string | null; loop: number | null; answers: GradedAnswer[];
};

export type Summary = { topic: Record<string, number>; language: Record<string, number>; notices: string[] };
export type DataVersion = {
  version: number; sha: string; train: number; validation: number; approved_by_person: number; summary: Summary; created_at: string;
  made_by: { pipeline_id: string | null; loop: number | null; left_out: number };
};
export type Speaker = "user" | "tool";
export type DataRow = { question: string; history?: { role: string; content: string }[]; learned?: number[]; speaker?: Speaker; answer: string; topic: string; language: string; approved_by: string; validation: boolean; mistake?: string };
export type TestMessage = { prompt: string; history: { role: string; content: string }[]; speaker?: Speaker; kind: string; meaning: string; reference: string };
export type ProjectData = {
  versions: DataVersion[]; topics: Record<string, string>;
  tests: { id: string; name: string; note: string; caution: string; main: boolean; rows: TestMessage[] }[];
};

/** One thing Saphira did for a question: what, on which side, how long, for how much. */
export type Did = { title: string; place: "mac" | "claude"; seconds: number; cost_usd: number };
export type Fact = { title: string; value: string; text: string };
type Ranged = { score: number; low: number; high: number };
/** What a version gained and lost. Written by the studio from its scores, never by Claude. */
export type GainAndLoss = {
  version: number; task: { name: string; questions: number; before: Ranged; after: Ranged } | null;
  general: { questions: number; guessing: number; before: Ranged; after: Ranged } | null; rows: { title: string; text: string }[];
};
/** A run that Saphira filled in. `follows` is the version it is compared with. */
export type AdvisedRun = {
  asks: string; follows: number | null; same_examples: boolean; model: string; method: MethodId; new_examples: number; focus: string; epochs: number; learning_rate: number; lora_rank: number;
  reasons: Record<"model" | "method" | "new_examples" | "epochs" | "learning_rate" | "lora_rank", string>; notes: string[];
};
/** `button` only opens a page of the studio. `notes` are written by the studio, under her answer. */
export type TalkTurn = {
  id: string; question: string; status: "open" | "done" | "failed" | "stopped"; error: string; model: string; cost_usd: number; sent: string; created_at: string; looked: Did[]; notes: string[];
  answer: { lead: string; text: string; rows: Fact[]; next: string[]; offer?: { name: string; href: string; rows: Fact[] } | null; reading?: GainAndLoss | null } | null;
  about: { import?: string; files?: { name: string; bytes: number }[] };
  button: { label: string; href: string; about: string } | null;
};
/** `answering` is the conversation that has a question without its answer yet. */
export type Talk = { id: string | null; answering: string | null; turns: TalkTurn[]; earlier: { id: string; question: string; last_at: string }[]; busy: boolean };

export type TraceGroup = "usable" | "no_answer" | "repeated" | "too_long" | "unreadable";
/** What a licence allows, in one sentence. `care` marks what to think about before an import. */
/** `original` is the licence of the first publication, when it is known to differ from the one on this copy. */
export type Licence = { name: string; short: string; line: string; link: string; care: boolean; original: string; original_link: string };
/** Where a public dataset comes from. Empty for files of the person. */
export type Origin = Partial<{ kind: "hub"; id: string; revision: string; licence: Licence; link: string; config: string; split: string; test_split: string; too_long: number; tokens: number; read: number; every: boolean }>;
export type ColumnRole = "question" | "answer" | "choices" | "system" | "messages";
export type ColumnsChosen = Record<ColumnRole, string> & { more: string[] };
export type FoundDataset = { id: string; downloads: number; size: string; languages: string; licence: Licence; gated: boolean; link: string };
/** `searched` holds the other words that were tried, `language` the one the search kept to, and `goal` what a first verb asked for. */
export type FoundDatasets = { found: FoundDataset[]; hidden: number; by_address: boolean; searched: string[]; language: string; goal: string };
export type AboutDataset = FoundDataset & { problem: string; most_rows: number; parts: { name: string; label: string; splits: { name: string; rows: number }[] }[] };
/** A dataset to start from, with one of its real rows. `hills` counts each type of answer. */
export type ChosenDataset = { goal: string; dataset: string; config: string; name: string; by: string; says: string; rows: number; hills: number[]; message: string; answer: string; same: string; language: string };
export type ChosenDatasets = { goals: string[]; read_on: string; datasets: ChosenDataset[] };
/** The last list of what is popular on Hugging Face. `learns` is what the first rows of a dataset teach, and `why` what stops the studio from using it. */
export type TrendingDatasets = { read_at: string; old: boolean; problem: string; datasets: { id: string; learns: string; why: string; rows: number }[] };
/** One line of the results: a real example, or `why` the studio can't use this dataset as it is. No `hills` when nearly every answer is of one type. */
export type DatasetLine = { dataset: string; why: string; columns: string[]; line: null | { config: string; says: string; hills: number[]; rows: number; message: string; answer: string; same: string; care: string[] } };
/** One thing a dataset can teach. `hills` are its types of answer, `hills_are` what they stand for, and `counted` how many rows they count.
 * `keeps` holds the labels kept when there are too many, and `learned` the kind of answer kept when calls and text are mixed. */
export type DatasetAnswer = {
  column: string; chosen: ColumnsChosen; kind: string; goal: string; says: string; title: string; fit: "good" | "fair" | "poor"; why: string; stop: string; read: number;
  keeps: string[]; uneven: boolean; learned: "calls" | "text" | null; hills_are: string; one_kind: boolean; amounts: number[];
  hills: { name: string; count: number }[]; counted: { rows: number; whole: boolean }; watch: string[];
  examples: { message: string; answer: string; type: string; mixed: boolean }[];
};
/** `rows` is its size, and `examples` how many are different when all of them were read. */
export type DatasetSummary = { columns: { name: string; kind: string; firsts: string[] }[]; chosen: ColumnsChosen; rows: number; examples: number; few: boolean; stop: string; answers: DatasetAnswer[]; languages: string[]; watch: string[]; selection?: DatasetSelection | null };
/** The rows to keep: the values of some columns, the longest example (0 leaves it to the studio), and whether the reasoning is learned. */
export type RowsKept = { keep: Record<string, string[]>; tokens: number; thoughts: boolean };
export type WhyOut = "failed" | "yours" | "long" | "repeated" | "unusable";
export type SelectedRow = { id: string; message: string; answer: string; thought: string; rejected: string; tokens: number; kind: WhyOut | ""; why: string; values: Record<string, string> };
export type SelectedColumn = { name: string; judges: boolean; sure: boolean; values: { name: string; rows: number; examples: number; kept: boolean }[] };
/** A place where the training would run. `late` is over the time that a training may take. */
export type TrainingPlace = { gpu: Machine; seconds: number; usd: number; memory_gb: number; has_gb: number; batch: number; able: boolean; late: boolean };
export type AdvisedTraining = TrainingPlace & { none: ""; learn: number; aside: number; test: number; other: TrainingPlace | null; model: string; method: string; passes: number; usual: number; minutes: number; rank: number; rate: number; patience: number; tokens: number; tried: boolean };
/** What a selection keeps. Each count beside a choice is what the person would keep by making it. `main` names the column of the hills. */
export type DatasetSelection = {
  read: number; examples: number; tokens: number; whole: boolean; main: string; asks: string; shortened: number; answers_cut: number; answer_tokens: number;
  limits: { tokens: number; examples: number }[]; thoughts: { kept: boolean; rows: number; without: number; with: number } | null;
  columns: SelectedColumn[]; left_out: { why: string; kind: WhyOut; rows: number }[]; rows: SelectedRow[];
  /** What `take` rows need: the person's amount or, until they choose one, the most that this Mac trains for free. `every` is what all the rows need, when that is more. */
  take: number; training: Training | null; every: (Training & { rows: number }) | null;
};
export type Training = AdvisedTraining | { none: "few"; least: number } | { none: "long"; minutes: number };
/** The parts of a dataset, each with what it is for or why it can't be used, and the first rows of the open one. */
export type DatasetParts = { config: string; split: string; parts: { name: string; label: string; rows: number; says: string; why: string }[]; rows: { message: string; answer: string }[] };
/** `summary` is null when the dataset can't be read, or when its part is still to be chosen. */
export type DatasetPage = { about: AboutDataset; config: string; split: string; summary: DatasetSummary | null; tests: string[]; offline: boolean; already: { benchmark: string; model: string; score: number; low: number; high: number }[] };
/** The page of what is on this Mac: a file, conversations, or a dataset just taken. `choices` are the usual ones for its use case. */
export type OwnPage = {
  import: string; name: string; unit: "examples" | "conversations"; origin: Origin; project: string; size: number; few: boolean;
  left_out: { count: number; why: string }[]; hidden: { kind: string; label: string; found: number }[];
  languages: string[]; choices: TraceChoices & { kind: "calls" | "text" | null }; refusal: string; answer: Omit<DatasetAnswer, "chosen" | "amounts"> & { single: boolean };
};
export type TraceImport = { id: string; origin: Origin; files: { name: string; bytes: number; format: string; conversations: number; fields: Record<string, string>; not_used: Record<string, number> }[]; words: string[]; project: string; created_at: string };
export type Traces = { imports: Omit<TraceImport, "words">[]; can_read: string; names_masked: boolean };
export type TraceReport = TraceImport & {
  name: string; suggested_name: { name: string; from: string }; shown: string[];
  names_that_come_back: { least: number; times: number; of: number; places: (NamePlace & { name: string })[] } | null;
  conversations: number; groups: Record<TraceGroup, number>; unreadable: Record<string, number>;
  details: { kind: string; label: string; found: number; sure: string }[]; names_found_by_model: boolean; names_measured: { found: number; tried: number };
  rated: Partial<Record<"good" | "bad" | "unrated", number>>; written_by: Record<string, number>;
  terms: { provider: string; line: string; quote: string; link: string; conversations: number; read_on: string }[];
  published_test: number; most_tokens: number; tokens_exact: boolean; test_sizes: number[]; usual: TraceChoices; masked_in?: number;
};
/** Where one masked name is. `name` tells it apart from the others, and is not the name itself. */
export type NamePlace = { conversation: string; message: number; piece: number };
/** The one real name asked for by a click. It stays in the memory of this page, and goes when the page closes. */
export type Revealed = {
  name: string; conversations: number; times: number; free: number; changed: number; said: number; longer: number;
  excerpts: { text: string; kind?: string; real?: boolean }[][];
};
export type TraceChoices = { rated: "good_or_unrated" | "good" | "all"; answers: "every" | "last"; test: number };
export type TraceLine = { id: string; first: string; turns: number; rated: string; at: string; details: number };
/** `answer` marks what can be learned. `fits` is false when the text before it is too long. */
export type TraceTalk = {
  id: string; at: string; rated: string; written_by: string; problem: string; group: TraceGroup;
  messages: { role: string; pieces: { text: string; kind?: string }[]; answer: boolean; fits: boolean }[];
};
export type TracePlan = {
  answers: Record<"learn" | "aside" | "test", number>; cut: number; conversations: Record<"learn" | "aside" | "test", number>; left_out: Record<string, number>; learns: { name: string; count: number }[];
  newest: boolean; people_known: boolean; published: boolean; goal: string; marker: string; labels_without_a_score: number; form: "calls" | "labels" | "many_labels" | "numbers" | "text"; form_name: string; mixed: boolean; kinds: string[]; training_prompt: string; refusal: string;
};

export type DraftAnswer = { name: string; means: string };
export type DraftRow = { id: number; message: string; answer: string; topic: string; language: string; by: "Claude" | "you" };
export type Said = { message: string; answer: string };
/** A change of many examples: a sentence, what it would do, then what it did. */
export type Change = {
  id: string; said: string; state: "reading" | "proposed" | "applied" | "undone" | "dropped" | "failed" | "stopped"; model: string; error: string; cost_usd: number; seconds: number;
  steps: string[]; note: string; new_examples: number; focus: string; touched: number;
  preview: null | { total: number; left: number; changed: number; removed: number; aside: { before: number; after: number }; broken: number; checked_again: number; kinds: { name: string; before: number; after: number }[]; samples: { before: Said; after: Said | null }[]; sha: string };
};
/** What the next run would start from. \`now\` is the change being read or proposed. */
export type NextSet = { rows: (Omit<DataRow, "approved_by"> & { id: number; status: string })[]; waiting: number; now: Change | null; applied: Change[]; private: boolean };

export type DraftPart = "examples" | "test";
/** A use case that starts from a sentence, before it exists. */
export type Draft = {
  id: string; sentence: string; model: string; state: "proposing" | "proposed" | "free" | "failed" | "stopped" | "open" | "made";
  job: "" | DraftPart; wanted: number; error: string; project: string; cost_usd: number; seconds: number; rules: string[];
  left_out: Partial<Record<DraftPart, Record<string, number>>>; created_at: string; test_read: boolean; examples: number; latest: DraftRow[]; test: DraftRow[]; most: Record<DraftPart, number>;
  proposal: null | {
    kind: "labels" | "tools" | "text"; missing: string; name: string; goal: string; labels: DraftAnswer[]; tools: (DraftAnswer & { arguments: { name: string; kind: string; means: string; optional: boolean }[] })[];
    languages: string[]; pairs: { message: string; answer: string }[]; doubtful: { pair: number; other: string; why: string; case: string }; answers: string[];
  };
};
export type DraftEntry = Pick<Draft, "id" | "sentence" | "state" | "job" | "created_at"> & { name: string };

/** How often the person agreed with the judge, and `then` on new answers after a rule changed. */
export type JudgeCheck = { agreed: number; of: number; then: { agreed: number; of: number } | null; seconds: number | null; ok: boolean };
export type JudgeCard = { id: number; number: number; of: number; question: string; answer: string; right: string; history: { role: string; content: string }[] };
export type JudgeApart = { question: string; answer: string; right: string; you: "yes" | "no"; your_rule: string; broken: number[] };
export type JudgeResult = { agreed: number; of: number; wanted: number; enough: number; complete: boolean; ok: boolean; too_kind: number; too_strict: number; apart: JudgeApart[] };
export type JudgeDesk = {
  stage: "rules" | "reading" | "scoring" | "check" | "result";
  /** `refusal` says why the rules in use can't score. `refused` and `passed` hold the rules of every finished check. */
  in_use: { rules: string[]; check: JudgeCheck | null; refusal: string }; rules: string[]; refused: string[][]; passed: string[][]; most_rules: number;
  again: boolean; fresh: boolean; checked: boolean; card: JudgeCard | null; result: JudgeResult | null;
  chosen: { read: number; passed: number; model: string; by_model: number; by_data: number } | null;
  phase: string; reason: string; seconds: number | null; cannot: string; versions: number;
  samples: { question: string; right: string }[];
  judge: { name: string; here: boolean; gb: number; free_gb: number; command: string };
};

/** A check that every run gets: a test of the use case, or the general questions. */
export type FixedCheck = { id: string; name: string; measures: string; questions: number; smallest_gap: number; seconds: number; decides: boolean; general: boolean };
/** A public benchmark that a person can add. `words` marks those that need a written answer. */
export type OfferedCheck = {
  id: string; name: string; source: string; measures: string; scored: string; guessing: number; words: boolean; link: string; licence: string; licence_link: string;
  questions: number; times: number; smallest_gap: number; seconds: number; measured: boolean; original_seconds: number; in_your_test: number;
};
/** What stopping early would have changed on the finished runs of this studio. */
export type Stopping = { runs: number; rows: { patience: number; kept_best: number; saved: number }[] };
/** What a new version could cost and take, with the settings on the page. */
export type Forecast = {
  claude_ceiling_usd: number; claude_uses: { writing: number; checking: number; proposing: number }; refusal: string; estimates: Record<string, Estimate[]>; stopping: Stopping;
  checks: { always: FixedCheck[]; instead: string; offered: Record<string, OfferedCheck[]> };
};
/** The least and the most seconds that some work should take. They are the same once it was measured. */
export type Span = { least: number; most: number };
/** The original and its prompts, measured before any training on messages kept aside. */
export type PromptCheck = {
  model: string; status: "none" | "waiting" | "running" | "stopped" | "done"; reason: string; phase: string; messages: number;
  /** What the first measure of this model brings to this Mac. */
  to_make: null | { download_gb: number; file_gb: number };
  estimate: Span & { measured: boolean }; time_left: Span | null; cannot: string; old: boolean; left_out: string; simulated: boolean;
  test: null | { name: string; questions: number; least_to_show: number | null };
  /** What the plain prompt already finds, and why a score moved without a new measure. Empty when there is nothing to say. */
  form: string; correction: string;
  result: null | { messages: number; best: string; room: "room" | "little" | "unclear"; title: string; at: string; lines: { name: string; label: string; score: number; low: number; high: number; seconds: number; timed?: string; about?: boolean; cut?: Cut; filled?: number | null; before_rule?: number }[] };
};
export type CheckRow = {
  id: string; name: string; general: boolean; asked: "messages" | "questions" | "games"; decides: boolean; detail: boolean; questions: number; studied: number; once?: boolean; against: string; guessing: number;
  before: Ranged; after: Ranged; gap: { gain: number; low: number; high: number; certain: boolean }; meaning: { tone: "good" | "bad" | "quiet"; word: string; more: string }; caution: string; key: string; cut?: string;
};
/** Every check of one version, and those it could still take. */
export type CheckTable = {
  version: number; title: string; line: string; rows: CheckRow[]; general_checks: number; copied: string; again: { wanted: string[]; said: string; seconds: number } | null; note: string; instead: string; left: OfferedCheck[]; cannot: string;
  job: { status: "waiting" | "running" | "stopped" | "done"; reason: string; phase: string; done: number; total: number; asked: string[] } | null;
};
/** `given` holds the answer of each time a question with choices was asked. */
type CheckAnswer = { answer: string; share: number; why: string; given?: string[] };
export type CheckAnswers = { version: number; name: string; rows: { question: string; options: string[]; right: string; studied: boolean; before: CheckAnswer; after: CheckAnswer }[] };

export type AgentWay = "words" | "emoji" | "tool_call" | "label";
export type Animal = "hare" | "owl" | "hedgehog" | "bird";
/** A model as somebody: `made` is where it comes from. `character` is empty until the person writes one for a trained version. */
export type TalkAgent = { id: string; name: string; animal: Animal; color: string; character: string; way: AgentWay; made: string; talks: boolean; changed?: boolean; memory_gb?: number; here?: boolean; place?: number };
/** Somebody joined or left just before the message of this place. */
export type Came = { before: number; seat: number; joined: boolean };
/** A change of the group that is made at the next turn: somebody joins, leaves, or takes the place of another. */
export type Asked = { number: number; joins: TalkAgent | null; leaves: string | null };
/** `heard` is something this model really said, with what it was told. */
export type Agent = TalkAgent & { memory_gb: number; changed: boolean; older: boolean; heard: { asked: string; answered: string } | null };
export type TalkLimits = { fewest: number; agents: number; messages: number; all_messages: number; minutes: number; remembered: number; subject_chars: number; name_chars: number; character_chars: number };
export type AgentsPage = {
  agents: Agent[]; suggested: string[]; subjects: string[]; limits: TalkLimits; animals: Animal[]; colors: string[]; close_colors: [string, string][]; free_gb: number | null;
  conversations: { id: string; subject: string; status: ConversationState["status"]; said: number; created_at: string; agents: Pick<TalkAgent, "name" | "animal" | "color">[] }[];
  swarms: { id: string; subject: string; models: string[]; created_at: string }[];
};
/** `to` and `answers` are only there when they are sure. `at` is the moment its first word shows, in seconds. */
export type TalkMessage = { place: number; seat: number; text: string; to: number | null; answers: number | null; ending: "done" | "looped" | "stopped"; piece: string; times: number; seconds: number; at: number };
/** What the studio did before the message was let in: why this agent, what it was told, and the tries it refused. */
export type Steered = { chosen: string; note: string; told: string; refused: { seat: number; text: string; why: string }[] };
export type ConversationState = {
  status: "waiting" | "running" | "paused" | "stopped" | "ended"; reason: string; phase: string; wanted: "" | "pause" | "stop";
  writing: { place: number; seat: number; to: number | null; answers: number | null } | null; said: number; until: number; can_go_on: boolean;
};
/** `agents` are by seat, with those who left. A message keeps the seat of its author for good. */
export type Conversation = { id: string; subject: string; created_at: string; agents: TalkAgent[]; came: Came[]; asked: Asked[]; refused: { number: number; reason: string }[]; state: ConversationState; messages: (TalkMessage & Steered)[]; limits: TalkLimits; colors: string[]; close_colors: [string, string][] };
/** A swarm from before the agents shared one thread: the same subject, several times over. */
export type OldSwarm = { id: string; subject: string; models: string[]; created_at: string; messages: { thread: number; seat: number; text: string; finished: boolean }[] };

/** What a model could be trained for. `start.now` is measured on messages kept aside, `trained` on the whole test. */
export type Goal = {
  id: string; name: string; says: string; test: string; questions: number; low: number; high: number; who: string; link: string; published_questions: number; epochs: number; more: [string, string][];
  start: Omit<PromptCheck, "result"> & { now: null | { score: number; low: number; high: number; label: string; messages: number } };
  /** Until every prompt is scored, there is no best prompt to compare with, so no gap. */
  trained: null | { version: number; before: null; after: number; so_far: string } | { version: number; before: number; after: number; so_far: ""; gain: number; low: number; high: number; certain: boolean; chosen_on: "aside" | "test" };
  warning: string; smallest_gain: [number, number]; training: { seconds: number; fits: boolean; examples: number; first_scores: Span; later_scores: Span; other_prompts: Span };
};
export type Goals = { model: string; name: string; title: string; line: string; simulated: boolean; goals: Goal[] };
