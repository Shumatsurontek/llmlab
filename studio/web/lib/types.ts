export type StepName = "write" | "check" | "approve" | "price" | "train" | "export" | "score" | "compare" | "propose";
export type StepStatus = "todo" | "running" | "waiting" | "done" | "skipped" | "failed" | "stopped";
export type PipelineStatus = "running" | "waiting" | "stopped" | "failed" | "done";
export type Writer = "claude" | "stand-in";
export type Baseline = "original" | "prompt" | "grammar" | "examples" | "thinking";
export type Variant = Baseline | "trained" | "reference";
export type Machine = "mac" | "L4";
export type Metrics = Record<string, number>;

export type Keep = "lowest_validation_loss" | "last_step";
export type MethodId = "lora" | "loraplus" | "dora" | "qlora" | "full";
export type Settings = {
  method: MethodId; epochs: number; learning_rate: number; lora_rank: number; batch_size: number; noise: number; seed: number; gpu: Machine; keep: Keep;
};
export type Method = { id: MethodId; name: string; line: string; uses_rank: boolean; learning_rate: number };
/** `measured` and `memory_measured` are true when a real run of the same kind gave the figure. */
export type Estimate = {
  gpu: Machine; method: MethodId; expected_usd: number; worst_usd: number; expected_seconds: number; measured: boolean; memory_gb: number; memory_measured: boolean;
};
export type Model = {
  id: string; name: string; parameters: string; download_gb: number; licence: string; licence_note: string; note: string;
  tried: boolean; sources: string[]; checked_on: string; estimates: Estimate[];
};
export type TestInfo = { id: string; name: string; note: string; questions: number };
export type Project = {
  id: string; name: string; goal: string; tests: TestInfo[]; main_test: string; judge: string; default_examples: number;
  metrics: Record<string, string>; main_metric: string; topics: Record<string, string>; approved: Record<Writer, number>;
};
export type PipelineSummary = {
  id: string; project: string; trainer: "fake" | "real"; writer: Writer; status: PipelineStatus; reason: string;
  loop: number; max_loops: number; created_at: string; model: string; method: MethodId; score: number | null; at: StepName | null;
};
export type Studio = {
  trainer: "fake" | "real";
  trouble: string;
  steps: { name: StepName; title: string; place: "claude" | "mac" | "you" | "gpu"; waits_for_you: boolean }[];
  projects: Project[];
  models: Model[];
  gpus: { id: Machine; name: string; place: "mac" | "modal"; batch_size: number }[];
  methods: Method[];
  starting_settings: Settings;
  default_model: string;
  claude_models: string[];
  variants: Record<Variant, string>;
  writer: Writer;
  budget: { limit_usd: number; spent_usd: number; held_usd: number };
  claude: { limit_usd: number; spent_usd: number; left_usd: number; ask_usd: Record<string, number>; question_chars: number };
  limits: {
    max_loops: number; min_train_examples: number; max_new_examples: number; examples_per_call: number; claude_turns: number;
    claude_seconds: number; claude_write_usd: Record<string, number>; claude_read_usd: Record<string, number>; proposals: number;
  };
  prices: { checked_on: string; source: string; budget_page: string };
  pipelines: PipelineSummary[];
};

export type Job = {
  kind: "train" | "export" | "score"; gpu: Machine; expected_seconds: number; expected_usd: number; max_seconds: number; worst_usd: number;
};
export type Proposal = {
  diagnosis: string; action: "run" | "stop"; reason: string; expected_gain: string; settings: Settings; previous: Settings;
  new_examples: number; focus: string; expected_usd: number; worst_usd: number; model: string;
};
export type Place = {
  gpu: Machine; name: string; settings: Settings; train_seconds: number; expected_seconds: number; expected_usd: number;
  worst_usd: number; measured: boolean; memory_gb: number; memory_measured: boolean; refusal: string;
};
export type Plan = {
  jobs: Job[]; places: Place[]; expected_usd: number; worst_usd: number; expected_seconds: number; train_seconds: number;
  total_steps: number; seconds_per_step: number; measured: boolean; settings: Settings; budget_usd: number; spent_usd: number;
  allowed: boolean; refusal: string; proposal?: Proposal | null; approved_usd?: number;
};

export type Versus = { better: number; worse: number; same: number; gain: number; low: number; high: number; detectable: number; certain: boolean };
/** A trained model against the best baseline, and against the best one that does not think first. */
export type Verdict = { best: Baseline; versus: Versus; fast: Baseline; versus_fast: Versus };
export type Comparison = { loops: { loop: number; score: number }[]; best_loop: number };

export type Step = {
  corrections?: string[]; loop: number; name: StepName; status: StepStatus; attempts: number; error: string; started_at: string | null; ended_at: string | null;
  seconds: number; inputs: Record<string, unknown>; outputs: Record<string, unknown>; cost: { gpu_usd: number; claude_usd: number } | null;
};
export type Pipeline = Omit<PipelineSummary, "model" | "method" | "score" | "at"> & {
  next_version: { claude_usd: number; refusal: string } | null;
  config: { model: string; writer_model: string; pilot_model: string; claude_ceiling_usd: number; score_tests: boolean };
  steps: Step[]; last_seq: number; gpu_unconfirmed: boolean;
};

export type Metric = {
  step: number; total: number; loss: number; validation_loss?: number; tokens_per_second: number; gpu_percent: number | null;
  memory_gb: number; memory_total_gb: number; elapsed: number; usd: number;
};
export type Payloads = {
  metric: Metric;
  sample: { step: number; items: { question: string; answer: string }[]; elapsed: number; usd: number };
  log: { line: string; elapsed?: number; usd?: number };
  phase: { name: string; elapsed?: number; usd?: number };
  progress: { done: number; total: number; latest?: { question: string; answer: string }[]; model?: string };
  connection: { online: boolean; detail: string };
  step: { status: StepStatus | "loop"; error?: string };
};
export type RunEvent = {
  [K in keyof Payloads]: { seq: number; loop: number; step: StepName; type: K; payload: Payloads[K]; at: string };
}[keyof Payloads];

export type Example = {
  id: number; source: string; batch_id: string; question: string; answer: string; meaning: string; language: string; topic: string;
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
  loss: number; validation_loss: number; kept_step: number; steps: number; bytes: number | null; on_this_mac: boolean; state: Scoring; gpu_usd: number; claude_usd: number;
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
export type Measured = { key: string; metrics: Metrics; low: number; high: number; seconds: number; judge: string; measured_at: string; wrong: number };
export type BenchmarkLine = {
  kind: Variant; label: string; model: string; bytes: number | null; train_job: string; tests: Record<string, Measured>; verdicts: Record<string, Verdict>; general: number | null; general_range: [number, number] | null; general_gap: { gain: number; certain: boolean } | null;
  version?: number; pipeline_id?: string; loop?: number; gpu_usd?: number; claude_usd?: number; examples?: number; data_version?: number;
  machine?: string; training_seconds?: number; kept_step?: number; steps?: number; state?: Scoring;
  settings?: Settings; peak_memory_gb?: number | null; aside?: OnAside | null;
};
export type Recipe = { system: string; examples: [string, string][]; forced: boolean; thinking_tokens: number };
export type Benchmark = {
  main_metric: string; main_test: string; metrics: Record<string, string>; columns: string[]; rule: string; correction: string; judge: string; tests: TestInfo[];
  prompts: Record<Baseline, Recipe>; general: { name: string; note: string; questions: number }; lines: BenchmarkLine[];
};
export type GradedAnswer = {
  question: string; history: { role: string; content: string }[]; answer: string; finished: boolean; meaning: number | null; passed: boolean;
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
export type DataRow = { question: string; answer: string; topic: string; language: string; approved_by: string; validation: boolean };
export type TestMessage = { prompt: string; history: { role: string; content: string }[]; kind: string; meaning: string; reference: string };
export type ProjectData = {
  versions: DataVersion[]; topics: Record<string, string>;
  tests: { id: string; name: string; note: string; main: boolean; rows: TestMessage[] }[];
};

/** What Claude answered to the last question asked at one place. `button` only opens a page of the studio. */
export type Answered = {
  id: string; question: string; answer: string; refused: string; read: string; model: string; cost_usd: number; created_at: string;
  button: { label: string; href: string; about: string } | null;
};
export type Asked = { last: Answered | null; busy: boolean };
