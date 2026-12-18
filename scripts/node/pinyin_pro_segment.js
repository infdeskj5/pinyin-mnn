// stdin: one text per line. stdout, per line: JSON array of pinyin-pro's words, which join back to the line.
// Usage: node pinyin_pro_segment.js <folder with node_modules> [extra dictionary: a name in @pinyin-pro/data, e.g. modern]
const path = require("path");
const fs = require("fs");
const load = (m) => require(require.resolve(m, { paths: [path.resolve(process.argv[2])] }));
const P = load("pinyin-pro");
if (process.argv[3]) {
  const d = load("@pinyin-pro/data/" + process.argv[3]);
  P.addDict(d.default || d);
}
const lines = fs.readFileSync(0, "utf8").split(/\r?\n/);
if (lines.length && lines[lines.length - 1] === "") lines.pop();
for (const text of lines) {
  if (!text) { console.log("[]"); continue; }
  let words = P.segment(text, { format: P.OutputFormat.AllSegment, toneType: "none" }).map((s) => s.origin);
  if (words.join("") !== text) words = Array.from(text); // should not happen
  console.log(JSON.stringify(words));
}
