// What a language model wrote from the sources of a result, after the service has checked it.

import type { ChatAnswer, ChatFound, Found } from "../api.ts";
import { readable } from "./evidence.ts";

export type Shown = ChatFound & Found;

/** The result together with what was written from it. An answer from the records, or none at all, is part of the result already. */
export function foundOf(result: ChatFound, final: ChatAnswer | null): Shown {
  if (!final || final.source === "records") return result;
  if (final.source === "none" && (result.route !== "search" || result.gate.tier === "LOW")) return result;
  const { state, text, cited, flags, notices, disclaimer } = final;
  return { ...result, written: { state, text, cited, flags, notices, disclaimer, model: result.model } };
}

/** What the records say, with the numbers of their sources in the way that a language model writes them. */
export const toldOf = ({ answer }: Pick<Found, "answer">) =>
  (answer?.statements ?? []).map(({ text, citations }) => `${text}${citations.map((number) => ` [${number}]`).join("")}`);

type Notice = { number: number | null; text: string };

/** "[1] IPC s. 302 is repealed. Repealed on 2024-07-01 by BNS, section 358." as one sentence, and the number of its source. */
function noticeOf(notice: string): Notice {
  const [, number, text] = /^\[(\d+)\]\s*(.*)$/s.exec(notice) ?? [null, null, notice];
  return { number: number === null ? null : Number(number), text: readable(text).replace(/ is repealed\. Repealed on /, " was repealed on ") };
}

/** The status of the cited law, without the sentences that the answer from the records has just told. */
export function noticesOf({ answer, written }: Pick<Found, "answer" | "written">): Notice[] {
  const told = ({ text }: Notice) => {
    const [, law, repeal] = /^(.+?) was (repealed on .+?)\.?$/.exec(text) ?? [];
    return law && answer?.statements.some((statement) => statement.text.startsWith(`${law} `) && readable(statement.text).includes(repeal));
  };
  const news = (sentence: string) => !answer?.statements.some((statement) => readable(statement.text).includes(sentence.trim()));
  return (written?.state === "answered" ? written.notices : []).map(noticeOf).filter((notice) => !told(notice))
    .map(({ number, text }) => ({ number, text: text.split(/(?<=\.)(?=\s+[A-Z])/).filter(news).join("").trim() })).filter(({ text }) => text);
}

/** What has to be known before the answer is relied on, unless the answer from the records has just told it. */
export function pointsOf({ gate, answer, written }: Pick<Found, "gate" | "answer" | "written">): string[] {
  const { state, flags = [] } = written ?? {};
  if (state === "refused") return [];
  const reasons = gate.reasons.filter((reason) => !answer?.statements.some(({ text }) => text.includes(readable(reason))));
  if (answer && state === "withheld") return [...reasons, "An explanation was written and withheld: it could not be confirmed from the sources."];
  if (answer && state === "abstained") return [...reasons, "The sources do not say more about it."];
  return [...reasons, ...flags.map(({ message }) => message)];
}
