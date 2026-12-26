// Regenerate the operation index from the source revisions in sources.json.
// Quarto uses the checked-in snapshot. It does not run this script.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdtempSync, mkdirSync, rmSync } from "node:fs";
import { join, dirname, basename, resolve } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const config = JSON.parse(readFileSync(join(here, "sources.json")));
const base = resolve(process.env.MLIR_REPOS || join(here, "../.."));
const llvm = join(base, config.llvm.directory);
const build = resolve(process.env.LLVM_BUILD || (llvm + "-build"));
const tblgen = join(build, "bin/llvm-tblgen");
const output = {};
const scratch = mkdtempSync(join(tmpdir(), "manual-ods-"));

function readRecords(dir, source) {
  const inc = [scratch, dirname(join(dir, source)), join(llvm, "mlir/include"),
    join(build, "tools/mlir/include"), join(dir, "include"), dir,
    join(dir, "compiler/src"), join(dir, "compiler/plugins/target/ROCM")];
  const args = ["--dump-json", ...inc.map(p => "-I" + p), join(dir, source)];
  return JSON.parse(execFileSync(tblgen, args, { maxBuffer: 256 * 1024 * 1024 }));
}

function fields(records, op) {
  const groups = { operands: [], settings: [], results: [], regions: [], successors: [] };
  for (const key of ["arguments", "results", "regions", "successors"]) {
    for (const [constraint, name] of op[key]?.args || []) {
      // Arg and Res attach effects or documentation around the constraint.
      const wrapper = records[constraint.def];
      const value = wrapper?.["!superclasses"]?.includes("OpVariable")
        ? records[wrapper.constraint.def] : wrapper;
      const classes = value?.["!superclasses"] || [];
      if (key === "arguments" && !classes.some(c =>
        ["TypeConstraint", "AttrConstraint", "Property", "PropertyConstraint"].includes(c))) {
        throw new Error("Unclassified " + op.opName + ":" + name + " (" + classes.join(",") + ")");
      }
      let bucket = key;
      if (key === "arguments") {
        bucket = classes.includes("TypeConstraint") ? "operands" : "settings";
      }
      const suffix = classes.some(c => c.startsWith("Variadic")) ? "*" :
        classes.some(c => c === "Optional" || c.startsWith("OptionalAttr")) ? "?" : "";
      groups[bucket].push((name || "(unnamed)") + suffix);
    }
  }
  return Object.fromEntries(Object.entries(groups)
    .filter(([, names]) => names.length).map(([key, names]) => [key, names.join(", ")]));
}

// Report declarations in the record, not models installed by a particular tool.
function behavior(records, op) {
  const traits = new Set(), interfaces = new Set(), effects = new Set();
  function effect({ def }, field) {
    const e = records[def];
    if (!e["!superclasses"].includes("SideEffect")) return;
    interfaces.add(e.interfaceTrait.replace(/::Trait$/, ""));
    const kind = e.effect.split("::").at(-1);
    effects.add(field ? kind + " on " + field : kind);
  }
  function visit({ def }) {
    const trait = records[def];
    const classes = trait["!superclasses"];
    if (trait.cppInterfaceName) interfaces.add(trait.cppInterfaceName);
    else if (!trait["!anonymous"]) traits.add(def);
    else if (classes.includes("AllMatchSameOperatorTrait"))
      traits.add(classes.at(-1) + "<" + trait.values.join(", ") + ">");
    if (classes.includes("TraitList")) trait.traits.forEach(visit);
    if (classes.includes("SideEffectsTraitBase")) {
      interfaces.add(trait.trait.replace(/::Trait$/, ""));
      for (const entry of trait.effects) effect(entry);
    }
  }
  op.traits.forEach(visit);
  for (const [constraint, name] of [...op.arguments.args, ...op.results.args]) {
    for (const entry of records[constraint.def]?.decorators || []) effect(entry, name);
  }
  const hooks = [
    [op.hasVerifier, "verify"], [op.hasRegionVerifier, "verifyRegions"],
    [op.hasFolder, "fold"], [op.hasCanonicalizeMethod, "canonicalize"],
    [op.hasCanonicalizer, "getCanonicalizationPatterns"],
    [op.hasCustomAssemblyFormat, "parse/print"]
  ].filter(([enabled]) => enabled).map(([, name]) => name);
  return {
    traits: [...traits].join(", ") || undefined,
    interfaces: [...interfaces].join(", ") || undefined,
    effects: [...effects].join(", ") || undefined,
    hooks: hooks.join(", ") || undefined
  };
}

function locate(dir, files, source, op, record) {
  const [file, number] = op["!locs"][0].split(":");
  // The generated named Linalg records originate in a tracked YAML file.
  if (file === "LinalgNamedStructuredOps.yamlgen.td") {
    const path = join(dirname(source), "LinalgNamedStructuredOps.yaml");
    const lines = readFileSync(join(dir, path), "utf8").split("\n");
    const index = lines.findIndex(l => l === "  cpp_class_name: " + record);
    if (index < 1 || lines[index - 1] !== "  name: " + op.opName)
      throw new Error("Missing named Linalg source for " + record);
    return path + "#L" + index; // The name precedes the class by one line.
  }
  let paths = files.get(file) || [];
  if (paths.length > 1) {
    const local = paths.filter(p => dirname(p) === dirname(source));
    paths = local.length ? local : paths.filter(p =>
      readFileSync(join(dir, p), "utf8").split("\n")[number - 1]?.includes(record));
  }
  if (paths.length !== 1) throw new Error("Ambiguous source: " + record + " in " + file);
  return paths[0] + "#L" + number;
}

function collect(project, { directory, revision, dialects }) {
  const dir = join(base, directory);
  const git = (...args) => execFileSync("git", ["-C", dir, ...args],
    { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }).trim();
  if (git("rev-parse", "HEAD") !== revision) throw new Error("Wrong revision in " + dir);
  const files = new Map();
  for (const p of git("ls-files", "--", "*.td", "*.td.inc").split("\n")) {
    const name = basename(p);
    if (!files.has(name)) files.set(name, []);
    files.get(name).push(p);
  }
  if (project === "dace") {
    // Two obsolete type-level declarations prevent LLVM 24 from reading
    // this 2023 tree. Leave the original tree and all op records untouched.
    const p = "SDFG/Dialect/Dialect.td";
    mkdirSync(dirname(join(scratch, p)), { recursive: true });
    const original = readFileSync(join(dir, "include", p), "utf8");
    writeFileSync(join(scratch, p), original
      .replace("let useFoldAPI = kEmitFoldAdaptorFolder;", "")
      .replace('SDFG_Type<"Sized">{', 'SDFG_Type<"Sized">{ let mnemonic = "sized";'));
  }
  for (const [dialect, inputs] of Object.entries(dialects)) {
    const entries = new Map();
    for (const source of inputs) {
      const records = readRecords(dir, source);
      for (const record of records["!instanceof"].Op || []) {
        const op = records[record];
        if (records[op.opDialect.def]?.name !== dialect) continue;
        const name = dialect + "." + op.opName;
        const entry = { name, record, source: locate(dir, files, source, op, record),
          ...fields(records, op), ...behavior(records, op) };
        if (entries.has(name) && JSON.stringify(entries.get(name)) !== JSON.stringify(entry))
          throw new Error("Conflicting definitions of " + name);
        entries.set(name, entry);
      }
    }
    // These chapters describe attributes, types or target metadata only.
    const noOps = ["llvm.dlti", "iree.iree_cpu", "iree.iree_map", "iree.rocm", "iree.iree_hexagon"];
    if (noOps.includes(project + "." + dialect) !== (entries.size === 0))
      throw new Error("Review operation coverage for " + project + "." + dialect);
    if (!entries.size) continue;
    // StableHLO and IREE both use "check". IREE also extends LLVM's Transform
    // dialect. Give each collection its own source tree and tool context.
    const qualified = (project === "stable" && dialect === "check") ||
      (project === "iree" && dialect === "transform");
    const key = qualified ? project + "." + dialect : dialect;
    if (output[key]) throw new Error("Duplicate dialect: " + key);
    output[key] = { project, operations: [...entries.keys()].sort().map(n => entries.get(n)) };
  }
}

try {
  for (const [name, project] of Object.entries(config)) collect(name, project);
  const chunks = Object.entries(output).map(([name, { project, operations }]) =>
    '  "' + name + '": {"project":"' + project + '","operations":[\n' +
    operations.map(o => "    " + JSON.stringify(o)).join(",\n") + "\n  ]}");
  writeFileSync(join(here, "operations.json"), "{\n" + chunks.join(",\n") + "\n}\n");
  console.log(Object.values(output).reduce((n, d) => n + d.operations.length, 0),
    "operations in", chunks.length, "lookup tables");
} finally {
  rmSync(scratch, { force: true, recursive: true });
}
