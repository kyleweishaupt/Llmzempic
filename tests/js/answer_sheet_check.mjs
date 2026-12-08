// Checks for web/js/answer-sheet.js, run by tests/test_answer_sheet_js.py:
//   node answer_sheet_check.mjs <answer-sheet.js>
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { answered, fileKey, matchRows, sheetAnswer } = await import(pathToFileURL(process.argv[2]).href);

assert.equal(fileKey("  C:\\Users\\me\\Pictures\\IMG_1.JPG "), "img_1.jpg");
assert.equal(fileKey("photos/2024/dog.png"), "dog.png");
assert.equal(fileKey(undefined), "");

const files = ["IMG_1.jpg", "img_2.jpeg", "Hot Dog.png", "IMG_1.jpg", "notes.webp"].map((name) => ({ name }));
const rows = [
	{ file: "img_1.JPG", output: { hot_dog: true } },
	{ file: "photos\\IMG_2", output: { hot_dog: false } },
	{ file: "hot dog.heic", output: { hot_dog: true } },
	{ file: "missing.jpg", output: { hot_dog: false } },
];
const { matches, unused } = matchRows(files, rows);
// Same name in any case (both copies), no extension, and another extension all match.
assert.deepEqual([...matches.keys()].sort(), [0, 1, 2, 3]);
assert.equal(matches.get(0), rows[0]);
assert.equal(matches.get(3), rows[0]);
assert.equal(matches.get(1), rows[1]);
assert.equal(matches.get(2), rows[2]);
assert.deepEqual(unused, [rows[3]]);
// A later row for the same file wins.
assert.equal(matchRows([{ name: "a.jpg" }], [{ file: "a.jpg", output: 1 }, { file: "A.jpg", output: 2 }]).matches.get(0).output, 2);

const blank = { note: "" };
const merged = sheetAnswer({ hot_dog: true }, blank);
assert.deepEqual(merged, { note: "", hot_dog: true });
merged.note = "changed";
assert.equal(blank.note, "", "the blank answer is copied, not shared");
assert.equal(sheetAnswer("yes", blank), "yes");

const required = [{ name: "hot_dog" }];
assert.equal(answered({ hot_dog: false }, required), true);
assert.equal(answered({ note: "" }, required), false);
assert.equal(answered("yes", required), false);
assert.equal(answered("yes", []), true);
console.log("ok");
