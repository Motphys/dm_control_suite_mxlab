// Check the strings that the dashboard displays from the published results.
import { readFileSync } from "node:fs";
import { translate } from "../public/en.mjs";

const data = JSON.parse(readFileSync(new URL("../public/results.json", import.meta.url), "utf8"));
const missing = new Set();
function check(source) {
  const translated = translate(source);
  if (/\p{Script=Han}|\{\d+\}|undefined/u.test(translated)) missing.add(source);
}
for (const task of data.catalog) check(task.name);
for (const run of data.results) {
  [run.name, run.description, run.status, run.simulation, run.definition, run.selection].forEach(
    check,
  );
  run.note.split("。").forEach(check);
  for (const [, label, unit] of run.fields) [label, unit].forEach(check);
  for (const [label, , , description] of run.observations) [label, description].forEach(check);
  for (const [title, , expression, meaning] of run.reward.components)
    [title, expression, meaning].forEach(check);
  check(run.reward.total);
  for (const [, manager, , detail] of run.environment) {
    if (manager === "observations") continue;
    check(manager === "actions" ? detail : detail.split(" · ").slice(1).join(" · "));
  }
}
if (missing.size) {
  console.error("Missing English translations in site/public/en.mjs", ...missing);
  process.exitCode = 1;
} else {
  console.log(`Checked English translations for ${data.results.length} tasks.`);
}
