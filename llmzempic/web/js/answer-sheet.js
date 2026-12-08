// Pairs the rows of a spreadsheet of answers with the image files being added. No DOM, so the
// matching can be checked under Node.

const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

// Rows name files as the user has them: a file name, or a path from any system.
export const fileKey = (name) => String(name ?? "").trim().split(/[\\/]/).pop().toLowerCase();
const stem = (key) => key.replace(/\.[^.]*$/, "");

// Match each row to the files of the same name (any case), else of the same name without the
// extension ("IMG_1" or "IMG_1.heic" for IMG_1.jpg). A file named twice gets the last row's answer.
// Returns { matches: Map(file index → row), unused: the rows that name none of the files }.
export function matchRows(files, rows) {
	const byName = new Map();
	const byStem = new Map();
	const index = (map, key, i) => (map.get(key) || map.set(key, []).get(key)).push(i);
	files.forEach((file, i) => {
		const key = fileKey(file.name);
		index(byName, key, i);
		index(byStem, stem(key), i);
	});
	const matches = new Map();
	const unused = [];
	for (const row of rows) {
		const key = fileKey(row.file);
		const hits = byName.get(key) || byStem.get(key) || byStem.get(stem(key));
		if (!hits) unused.push(row);
		else for (const i of hits) matches.set(i, row);
	}
	return { matches, unused };
}

// A row's answer on top of a blank one, so the fields the sheet leaves out stay unanswered.
export const sheetAnswer = (output, blank) => (isObj(output) ? { ...structuredClone(blank), ...structuredClone(output) } : structuredClone(output));

// Whether an answer sets every required field.
export const answered = (answer, required) => required.every((f) => isObj(answer) && answer[f.name] !== undefined);
