import { Fragment, type ReactNode } from "react";

// Small Markdown subset for model replies, built as React nodes (no raw HTML).

function inline(text: string, key: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let i = 0;
  while ((match = pattern.exec(text))) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    const token = match[0];
    const k = `${key}-${i++}`;
    if (token.startsWith("**")) parts.push(<strong key={k}>{token.slice(2, -2)}</strong>);
    else if (token.startsWith("`")) parts.push(<code key={k}>{token.slice(1, -1)}</code>);
    else parts.push(<em key={k}>{token.slice(1, -1)}</em>);
    last = match.index + token.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function lines(text: string, key: string): ReactNode[] {
  return text.split("\n").map((line, i) => (
    <Fragment key={`${key}-l${i}`}>
      {i > 0 && <br />}
      {inline(line, `${key}-l${i}`)}
    </Fragment>
  ));
}

type TableBlock = { header: string[]; rows: string[][]; end: number };

/** Split a GFM row while accepting optional outer pipes and escaped `\|`. */
function tableCells(line: string): string[] | null {
  let value = line.trim();
  if (!value.includes("|")) return null;
  if (value.startsWith("|")) value = value.slice(1);
  if (value.endsWith("|") && !value.endsWith("\\|")) value = value.slice(0, -1);
  const cells: string[] = [];
  let cell = "";
  for (let i = 0; i < value.length; i += 1) {
    const char = value[i];
    if (char === "\\" && value[i + 1] === "|") {
      cell += "|";
      i += 1;
    } else if (char === "|") {
      cells.push(cell.trim());
      cell = "";
    } else {
      cell += char;
    }
  }
  cells.push(cell.trim());
  return cells.length >= 2 ? cells : null;
}

function isTableSeparator(cells: string[] | null): cells is string[] {
  return Boolean(cells && cells.length >= 2 && cells.every((cell) => /^:?-{3,}:?$/.test(cell)));
}

/** Return one table at `start`, or null for ordinary pipe-containing prose. */
function tableAt(source: string[], start: number): TableBlock | null {
  const header = tableCells(source[start]);
  if (!header || !isTableSeparator(tableCells(source[start + 1] ?? ""))) return null;
  const rows: string[][] = [];
  let end = start + 2;
  while (end < source.length && source[end].trim()) {
    const row = tableCells(source[end]);
    if (!row) break;
    rows.push(row);
    end += 1;
  }
  return { header, rows, end };
}

export function Markdown({ text, hideProjectMemoryMarkers = false }: {
  text: string;
  hideProjectMemoryMarkers?: boolean;
}) {
  const blocks: ReactNode[] = [];
  const source = text.replace(/\r\n/g, "\n").split("\n");
  const isMemoryMarker = (line: string) => hideProjectMemoryMarkers &&
    /^<!-- novelagi:(project-memory:(start|end)|memory-entry \{.*\}) -->$/.test(line);
  let i = 0;
  let n = 0;
  while (i < source.length) {
    const line = source[i];
    const key = `b${n++}`;
    if (line.startsWith("```")) {
      const body: string[] = [];
      i++;
      while (i < source.length && !source[i].startsWith("```")) body.push(source[i++]);
      i++;
      blocks.push(
        <pre key={key} className="md-code">
          {body.join("\n")}
        </pre>,
      );
      continue;
    }
    const table = tableAt(source, i);
    if (table) {
      blocks.push(
        <div key={key} className="md-table-scroll">
          <table className="md-table">
            <thead><tr>{table.header.map((cell, j) => (
              <th key={`${key}-head-${j}`}>{inline(cell, `${key}-head-${j}`)}</th>
            ))}</tr></thead>
            <tbody>{table.rows.map((row, j) => <tr key={`${key}-row-${j}`}>{row.map((cell, k) => (
              <td key={`${key}-row-${j}-${k}`}>{inline(cell, `${key}-row-${j}-${k}`)}</td>
            ))}</tr>)}</tbody>
          </table>
        </div>,
      );
      i = table.end;
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      blocks.push(
        <p key={key} className={`md-h md-h${heading[1].length}`}>
          {inline(heading[2], key)}
        </p>,
      );
      i++;
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      const items: string[] = [];
      while (i < source.length && /^\s*([-*]|\d+\.)\s+/.test(source[i])) {
        items.push(source[i].replace(/^\s*([-*]|\d+\.)\s+/, ""));
        i++;
      }
      const children = items.map((item, j) => <li key={j}>{inline(item, `${key}-${j}`)}</li>);
      blocks.push(ordered ? <ol key={key}>{children}</ol> : <ul key={key}>{children}</ul>);
      continue;
    }
    if (!line.trim() || isMemoryMarker(line)) {
      i++;
      continue;
    }
    const para: string[] = [];
    while (
      i < source.length &&
      source[i].trim() &&
      !isMemoryMarker(source[i]) &&
      !source[i].startsWith("```") &&
      !tableAt(source, i) &&
      !/^(#{1,4})\s/.test(source[i]) &&
      !/^\s*([-*]|\d+\.)\s+/.test(source[i])
    ) {
      para.push(source[i++]);
    }
    blocks.push(<p key={key}>{lines(para.join("\n"), key)}</p>);
  }
  return <div className="md">{blocks}</div>;
}
