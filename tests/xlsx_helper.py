"""Build small .xlsx files the way spreadsheet apps write them, for import tests (no openpyxl needed)."""

import zipfile
from xml.sax.saxutils import escape

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"


def _ref(col, row):
	name = ""
	col += 1
	while col:
		col, rem = divmod(col - 1, 26)
		name = chr(65 + rem) + name
	return f"{name}{row}"


def make_xlsx(path, rows, sheet="worksheets/data.xml"):
	"""rows: lists of cells. str cells go to shared strings, bool and numbers keep their type, None is an
	empty (omitted) cell. The first sheet lives at xl/<sheet>, so readers must follow the relationships."""
	shared, index = [], {}
	lines = []
	for r, cells in enumerate(rows, start=1):
		out = []
		for c, value in enumerate(cells):
			ref = _ref(c, r)
			if value is None:
				continue
			if isinstance(value, bool):
				out.append(f'<c r="{ref}" t="b"><v>{int(value)}</v></c>')
			elif isinstance(value, (int, float)):
				out.append(f'<c r="{ref}"><v>{value}</v></c>')
			elif value.startswith("inline:"):
				out.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(value[7:])}</t></is></c>')
			else:
				if value not in index:
					index[value] = len(shared)
					shared.append(value)
				out.append(f'<c r="{ref}" t="s"><v>{index[value]}</v></c>')
		lines.append(f'<row r="{r}">{"".join(out)}</row>')
	strings = "".join(f"<si><t xml:space=\"preserve\">{escape(s)}</t></si>" for s in shared)
	with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
		zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
		zf.writestr("_rels/.rels", f'<?xml version="1.0"?><Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
		zf.writestr("xl/workbook.xml", f'<?xml version="1.0"?><workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
			f'<sheet name="Answers" sheetId="1" r:id="rId3"/><sheet name="Other" sheetId="2" r:id="rId4"/></sheets></workbook>')
		zf.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0"?><Relationships xmlns="{PKG}">'
			f'<Relationship Id="rId1" Type="{REL}/sharedStrings" Target="sharedStrings.xml"/>'
			f'<Relationship Id="rId3" Type="{REL}/worksheet" Target="{sheet}"/>'
			f'<Relationship Id="rId4" Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
		zf.writestr("xl/sharedStrings.xml", f'<?xml version="1.0"?><sst xmlns="{MAIN}" count="{len(shared)}">{strings}</sst>')
		zf.writestr(f"xl/{sheet}", f'<?xml version="1.0"?><worksheet xmlns="{MAIN}"><sheetData>{"".join(lines)}</sheetData></worksheet>')
		zf.writestr("xl/worksheets/sheet1.xml", f'<?xml version="1.0"?><worksheet xmlns="{MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>wrong sheet</t></is></c></row></sheetData></worksheet>')
	return path
