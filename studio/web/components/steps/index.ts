import type { Run } from "@/lib/use-run";
import type { Step, StepName } from "@/lib/types";
import { ApproveStep } from "./approve";
import { CheckStep } from "./check";
import { CompareStep } from "./compare";
import { ExportStep } from "./export";
import { PriceStep } from "./price";
import { ProposeStep } from "./propose";
import { ScoreStep } from "./score";
import { TrainStep } from "./train";
import { WriteStep } from "./write";

export type StepProps = {
  step: Step;
  run: Run;
  /** Returns to the step the run is at. */
  follow: () => void;
};

/** What a person follows. The pipeline does each part in one or several steps. */
export const PARTS: { title: string; steps: StepName[] }[] = [
  { title: "Examples", steps: ["write", "check", "approve"] },
  { title: "Price", steps: ["price"] },
  { title: "Training", steps: ["train"] },
  { title: "Score", steps: ["export", "score", "compare"] },
  { title: "Next version", steps: ["propose"] },
];

export const STEP_VIEWS: Record<StepName, React.ComponentType<StepProps>> = {
  write: WriteStep,
  check: CheckStep,
  approve: ApproveStep,
  price: PriceStep,
  train: TrainStep,
  score: ScoreStep,
  compare: CompareStep,
  export: ExportStep,
  propose: ProposeStep,
};
