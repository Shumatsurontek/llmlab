import { Emojis } from "@/components/kit";
import { callOf } from "@/lib/conversation";
import type { AgentWay } from "@/lib/types";

/** What an agent says, the way it says it: words, emoji or an action. An action is only shown, never run. */
export function Spoken({ way, text }: { way: AgentWay; text: string }) {
  const call = way === "tool_call" ? callOf(text) : null;
  if (call) return <code className="call-line">{call.tool}({call.values.map(([name, value], index) => <span key={name}>{index > 0 && ", "}<i>{name}: </i>{value}</span>)})</code>;
  return <Emojis text={text} />;
}
