#!/usr/bin/env bash
# Verify that release x86-64 artifacts stay within the x86-64-v2 CPU baseline.
# Scans final disassembly, not CMake option names: target-local -m* flags can
# override a global -march and were the source of SI-042's Sandy Bridge SIGILL.
set -uo pipefail
export LC_ALL=C

SELF_TEST=0
if [ "${1:-}" = "--self-test" ]; then
    SELF_TEST=1
    shift
fi

fail() { echo "FAIL: x86-64-v2 ISA scan: $*" >&2; return 1; }

require_tools() {
    local tool
    for tool in objdump readelf python3 find mktemp readlink stat grep ar as cc od tr; do
        command -v "${tool}" >/dev/null 2>&1 || {
            echo "FAIL: x86-64-v2 ISA scan: required tool not found: ${tool}" >&2
            return 1
        }
    done
}

is_archive() {
    local path="$1" magic=""
    IFS= read -r -N 8 magic <"${path}" || true
    [ "${magic}" = $'!<arch>\n' ] || [ "${magic}" = $'!<thin>\n' ]
}

is_elf_magic() {
    local path="$1" magic
    magic="$(od -An -tx1 -N4 -- "${path}" 2>/dev/null | tr -d ' \n')" || return 1
    [ "${magic}" = "7f454c46" ]
}

validate_elf_header() {
    local path="$1" hdr
    if ! hdr="$(LC_ALL=C readelf -h -- "${path}" 2>/dev/null)"; then
        fail "malformed/unreadable ELF: ${path}"
        return 1
    fi
    grep -qE 'Class:[[:space:]]+ELF64' <<<"${hdr}" || {
        fail "non-ELF64 artifact in x86-64 release scan: ${path}"
        return 1
    }
    grep -qE 'Machine:[[:space:]]+Advanced Micro Devices X86-64' <<<"${hdr}" || {
        fail "non-x86-64 ELF in x86-64 release scan: ${path}"
        return 1
    }
}

SCANNED_UNITS=0
scan_one() {
    local artifact="$1" raw sections members rc unit_count is_ar=0
    raw="$(mktemp)" || return 1
    sections="$(mktemp)" || { rm -f "${raw}"; return 1; }
    members="$(mktemp)" || { rm -f "${raw}" "${sections}"; return 1; }
    is_archive "${artifact}" && is_ar=1

    if [ "${is_ar}" -eq 1 ]; then
        if ! LC_ALL=C ar t -- "${artifact}" >"${members}" 2>/dev/null; then
            rm -f "${raw}" "${sections}" "${members}"
            fail "ar could not enumerate members in ${artifact}"
            return 1
        fi
        unit_count="$(grep -c '^' "${members}" || true)"
        if [ "${unit_count:-0}" -le 0 ]; then
            rm -f "${raw}" "${sections}" "${members}"
            fail "archive has no members: ${artifact}"
            return 1
        fi
    else
        unit_count=1
    fi

    if ! LC_ALL=C readelf -SW -- "${artifact}" >"${sections}" 2>/dev/null; then
        rm -f "${raw}" "${sections}" "${members}"
        fail "readelf could not inspect executable sections in ${artifact}"
        return 1
    fi

    # --insn-width=16 keeps every x86 instruction (max 15 bytes) on one line.
    # A single objdump invocation owns both encoding and mnemonic checks. Archive
    # member headers are reconciled in order against independent `ar t` output.
    if ! LC_ALL=C objdump -d -M intel --insn-width=16 -- "${artifact}" >"${raw}" 2>/dev/null; then
        rm -f "${raw}" "${sections}" "${members}"
        fail "objdump could not disassemble ${artifact}"
        return 1
    fi
    SCANNED_UNITS=$((SCANNED_UNITS + unit_count))

    python3 - "${artifact}" "${raw}" "${is_ar}" "${sections}" "${members}" <<'PY'
import os
import re
import subprocess
import sys

artifact, path, archive_flag, sections_path, members_path = sys.argv[1:]
is_archive = archive_flag == "1"
with open(members_path, encoding="utf-8", errors="strict") as members_fh:
    archive_members = members_fh.read().splitlines()
legacy_prefixes = {
    0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65,  # segment overrides
    0x66, 0x67,                          # operand/address size
    0xF0, 0xF2, 0xF3,                    # lock/rep prefixes
}
mnemonic_prefixes = {
    "addr16", "addr32", "data16", "data32", "lock", "rep", "repe", "repz",
    "repne", "repnz", "bnd", "notrack", "xacquire", "xrelease", "cs", "ds",
    "es", "fs", "gs", "ss",
}
forbidden = {
    # BMI1/BMI2 (VEX normally catches these; names are a second independent net).
    "andn", "bextr", "blsi", "blsmsk", "blsr", "bzhi", "mulx", "pdep", "pext",
    "rorx", "sarx", "shlx", "shrx",
    # Non-backward-compatible post-v2 instructions using legacy encodings.
    "movbe", "rdrand", "rdseed", "adcx", "adox", "aesenc", "aesenclast", "aesdec",
    "aesdeclast", "aesimc", "aeskeygenassist", "pclmulqdq", "sha1rnds4", "sha1nexte",
    "sha1msg1", "sha1msg2", "sha256rnds2", "sha256msg1", "sha256msg2", "rdfsbase",
    "rdgsbase", "wrfsbase", "wrgsbase", "invpcid", "xbegin", "xend", "xabort",
    "xtest", "clflushopt", "clwb", "cldemote", "rdpkru", "wrpkru", "monitorx",
    "mwaitx", "clzero", "wbnoinvd", "umonitor", "umwait", "tpause", "pconfig",
    "ptwrite", "enqcmd", "enqcmds", "serialize", "hreset", "xsaves", "xrstors",
    "xsavec", "rdpid", "rdpru", "movdiri", "movdir64b", "prefetchit0", "prefetchit1",
    "setssbsy", "clrssbsy", "clui", "stui", "testui", "senduipi", "uiret", "wrmsrns", "lkgs",
    "loadiwkey", "encodekey128", "encodekey256", "aesencwide128kl",
    "aesdecwide128kl", "aesencwide256kl", "aesdecwide256kl", "xsaveopt",
    "gf2p8affineqb", "gf2p8affineinvqb", "gf2p8mulb", "xsusldtrk", "xresldtrk",
    "urdmsr", "uwrmsr", "rdsspq", "rdsspd", "wrssq", "wrssd", "wrussq", "wrussd",
    "rstorssp", "saveprevssp", "incsspq", "incsspd", "aadd", "aand", "aor", "axor",
    "cmpbexadd", "cmpnbexadd", "cmplxadd", "cmpnlxadd", "cmpoxadd", "cmpnoxadd",
    "cmpsxadd", "cmpnsxadd", "cmpzxadd", "cmpnzxadd",
}
# TZCNT/LZCNT are intentionally not rejected: their REP-BSF/REP-BSR encodings execute on
# pre-BMI1/ABM CPUs rather than SIGILL. SI-042 guards startup/runtime instruction safety.
# Empty/data-only objects legitimately have no disassembly. For archives, reconcile the ordered
# member stream from readelf and objdump against independent `ar t` output. Index identity preserves
# duplicate names, and exact outer-delimiter parsing permits valid inner parentheses/brackets.
section_re = re.compile(
    r"\[\s*\d+\]\s+\S+\s+\S+\s+\S+\s+\S+\s+([0-9a-fA-F]+)\s+\S+\s+([A-Z]+)"
)
violations = []
expected_units = set()
readelf_members = []
section_unit = 0 if not is_archive else None


def archive_display(index, fallback="unknown"):
    if 0 <= index < len(archive_members):
        member = archive_members[index]
        ordinal = sum(item == member for item in archive_members[:index + 1])
        return f"{artifact}({member}#{ordinal})"
    return f"{artifact}({fallback}#unexpected-{index + 1})"


with open(sections_path, encoding="utf-8", errors="replace") as section_fh:
    for section_line_no, section_line in enumerate(section_fh, 1):
        if section_line.startswith("File:"):
            if not is_archive:
                violations.append((artifact, section_line_no, "unexpected readelf File delimiter",
                                   section_line.rstrip()))
                section_unit = None
                continue
            rendered = section_line.rstrip("\n")
            prefix = f"File: {artifact}"
            suffix = rendered[len(prefix):] if rendered.startswith(prefix) else ""
            if len(suffix) < 2 or suffix[0] not in "([" \
                    or suffix[-1] != {"(": ")", "[": "]"}.get(suffix[0]):
                violations.append((artifact, section_line_no, "malformed readelf archive delimiter",
                                   rendered))
                section_unit = None
                continue
            member = suffix[1:-1]
            section_unit = len(readelf_members)
            readelf_members.append(member)
            continue
        section = section_re.search(section_line)
        if section and int(section.group(1), 16) > 0 and "X" in section.group(2):
            if section_unit is None:
                violations.append((artifact, section_line_no,
                                   "executable section without valid archive delimiter",
                                   section_line.rstrip()))
            else:
                expected_units.add(section_unit)

if is_archive and readelf_members != archive_members:
    violations.append((artifact, 0, "readelf archive occurrence stream mismatch",
                       f"ar={archive_members!r}; readelf={readelf_members!r}"))

line_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s+)+)(.*)$")
header_re = re.compile(r"^(.*):[ \t]+file format[ \t]+(\S+)[ \t]*$")
parsed_by_unit = {}
observed_mnemonics = set()
objdump_headers = []
unit_key = None if is_archive else 0
unit = artifact
with open(path, encoding="utf-8", errors="replace") as fh:
    for line_no, line in enumerate(fh, 1):
        header = header_re.match(line.rstrip("\n"))
        if header:
            member = header.group(1)
            objdump_headers.append(member)
            if is_archive:
                unit_key = len(objdump_headers) - 1
                unit = archive_display(unit_key, member)
                if unit_key >= len(archive_members) or member != archive_members[unit_key]:
                    violations.append((unit, line_no, "objdump archive occurrence mismatch",
                                       line.rstrip()))
            else:
                unit_key = 0
                unit = artifact
                if len(objdump_headers) != 1 or member != artifact:
                    violations.append((artifact, line_no, "objdump object delimiter mismatch",
                                       line.rstrip()))
            if header.group(2) != "elf64-x86-64":
                violations.append((unit, line_no, f"non-x86-64 object format {header.group(2)}", line.rstrip()))
            continue
        match = line_re.match(line)
        if not match:
            continue
        if unit_key is None:
            violations.append((artifact, line_no, "instruction before object delimiter", line.rstrip()))
            continue
        parsed_by_unit[unit_key] = parsed_by_unit.get(unit_key, 0) + 1
        code = [int(b, 16) for b in match.group(1).split()]
        text = match.group(2).strip()

        # Skip legal legacy and REX prefixes, then inspect the actual opcode prefix.
        index = 0
        while index < len(code) and (code[index] in legacy_prefixes or 0x40 <= code[index] <= 0x4F):
            index += 1
        if index < len(code):
            opcode = code[index]
            if opcode in (0xC4, 0xC5, 0x62):
                violations.append((unit, line_no, "VEX/EVEX encoding", line.rstrip()))
            elif opcode == 0xD5:
                violations.append((unit, line_no, "APX REX2 encoding", line.rstrip()))
            elif opcode == 0x8F and index + 1 < len(code) and (code[index + 1] & 0x1F) >= 8:
                violations.append((unit, line_no, "AMD XOP encoding", line.rstrip()))

        # Objdump may render a legal prefix as the first token (for example
        # `addr32 shlx`). Peel prefixes and evaluate the actual mnemonic.
        tokens = text.split()
        mnemonic = ""
        for token in tokens:
            candidate = token.rstrip(":").lower()
            if candidate in mnemonic_prefixes or candidate.startswith("rex"):
                continue
            mnemonic = candidate
            break
        if not mnemonic:
            violations.append((unit, line_no, "unparseable mnemonic", line.rstrip()))
            continue
        if mnemonic in {"(bad)", "bad"} or mnemonic.startswith("."):
            violations.append((unit, line_no, f"pseudo-disassembly token {mnemonic}", line.rstrip()))
            continue
        if not re.fullmatch(r"[a-z][a-z0-9]*", mnemonic):
            violations.append((unit, line_no, f"invalid mnemonic token {mnemonic}", line.rstrip()))
            continue
        observed_mnemonics.add(mnemonic)
        if mnemonic.startswith("v") or mnemonic in forbidden \
                or mnemonic.startswith("tile") or mnemonic.startswith("tdp") \
                or mnemonic.startswith("tcmm"):
            violations.append((unit, line_no, f"forbidden mnemonic {mnemonic}", line.rstrip()))

expected_objdump_headers = archive_members if is_archive else [artifact]
if objdump_headers != expected_objdump_headers:
    violations.append((artifact, 0, "objdump object occurrence stream mismatch",
                       f"expected={expected_objdump_headers!r}; objdump={objdump_headers!r}"))

for expected_unit in sorted(expected_units):
    if parsed_by_unit.get(expected_unit, 0) == 0:
        display = archive_display(expected_unit) if is_archive else artifact
        violations.append((display, 0, "no parseable instructions",
                           "readelf found executable bytes but objdump yielded no parsed instruction"))

# Structural feature classification: ask GNU as whether each observed mnemonic belongs to the
# explicit x86-64-v2 profile. Supplying no operands intentionally reaches operand-validation for
# supported instructions; extension mnemonics are rejected earlier as "not supported". This avoids
# making Sandy Bridge safety depend on an ever-incomplete deny list. TZCNT/LZCNT and CET ENDBR are
# explicit compatibility aliases: their encodings execute as BSF/BSR/NOP on older CPUs.
safe_compat_aliases = {"tzcnt", "lzcnt", "endbr64", "endbr32"}
classify_mnemonics = sorted(observed_mnemonics - safe_compat_aliases)
if classify_mnemonics:
    asm_source = ".text\n" + "\n".join(classify_mnemonics) + "\n"
    classifier_env = os.environ.copy()
    classifier_env["LC_ALL"] = "C"
    classified = subprocess.run(
        ["as", "--64", "-march=generic64+sse3+ssse3+sse4.1+sse4.2+popcnt+cx16+lahf_sahf",
         "-o", "/dev/null", "-"],
        input=asm_source, text=True, capture_output=True, env=classifier_env,
    )
    diagnostic_re = re.compile(r"^\{standard input\}:(\d+): Error: (.*)$")
    errors_seen = 0
    for diagnostic in classified.stderr.splitlines():
        if "Error:" not in diagnostic:
            continue
        errors_seen += 1
        match = diagnostic_re.match(diagnostic)
        if not match:
            violations.append((artifact, 0, "unmatched GNU as diagnostic", diagnostic))
            continue
        source_line = int(match.group(1))
        index = source_line - 2  # line 1 is the synthetic .text directive
        if index < 0 or index >= len(classify_mnemonics):
            violations.append((artifact, 0, "out-of-range GNU as diagnostic", diagnostic))
            continue
        mnemonic = classify_mnemonics[index]
        message = match.group(2)
        # Closed allowlist: a supported mnemonic with deliberately omitted operands must reach
        # exactly this operand-form diagnostic. Every other assembler error fails closed.
        if message == f"number of operands mismatch for `{mnemonic}'":
            continue
        if message == f"`{mnemonic}' is not supported on `generic64.sse3.ssse3.sse4.1.sse4.2.cx16.lahf_sahf'":
            violations.append((artifact, 0, f"mnemonic outside x86-64-v2: {mnemonic}", diagnostic))
        elif message.startswith("no such instruction:"):
            violations.append((artifact, 0, f"unclassifiable mnemonic: {mnemonic}", diagnostic))
        else:
            violations.append((artifact, 0, f"unaccounted GNU as diagnostic for {mnemonic}", diagnostic))
    if classified.returncode not in (0, 1) or "Fatal error" in classified.stderr:
        violations.append((artifact, 0, "GNU as feature classifier failed", classified.stderr.strip()))
    elif classified.returncode == 1 and errors_seen == 0:
        violations.append((artifact, 0, "GNU as classifier failed without mapped errors", classified.stderr.strip()))

if violations:
    print(f"  forbidden post-v2 instruction(s) in {artifact}", file=sys.stderr)
    seen = set()
    for unit, line_no, kind, line in violations:
        key = (unit, line_no, line)
        if key in seen:
            continue
        seen.add(key)
        print(f"    {unit}: {kind}: {line}", file=sys.stderr)
        if len(seen) >= 10:
            break
    sys.exit(1)
PY
    rc=$?
    rm -f "${raw}" "${sections}" "${members}"
    return "${rc}"
}

collect_scannables() {
    local path="$1" out="$2" candidate all broken failed=0
    if [ -L "${path}" ] && [ ! -e "${path}" ]; then
        fail "broken explicit artifact alias: ${path}"
        return 1
    fi
    if [ -f "${path}" ]; then
        [ -r "${path}" ] || { fail "unreadable explicit artifact: ${path}"; return 1; }
        if is_elf_magic "${path}"; then
            validate_elf_header "${path}" || return 1
            printf '%s\0' "${path}" >>"${out}"
        elif is_archive "${path}"; then
            printf '%s\0' "${path}" >>"${out}"
        else
            fail "explicit scan path is neither ELF nor GNU archive: ${path}"
            return 1
        fi
        return 0
    fi
    [ -d "${path}" ] || { fail "scan path missing/not a file or directory: ${path}"; return 1; }

    broken="$(find "${path}" -xtype l -print -quit 2>/dev/null)" || {
        fail "could not inspect aliases under ${path}"
        return 1
    }
    [ -z "${broken}" ] || { fail "broken artifact alias under ${path}: ${broken}"; return 1; }
    all="$(mktemp)" || return 1
    if ! find -L "${path}" -type f -print0 >"${all}"; then
        rm -f "${all}"
        fail "find traversal failed under ${path}"
        return 1
    fi
    while IFS= read -r -d '' candidate; do
        if [ ! -r "${candidate}" ]; then
            fail "unreadable file encountered under scan root: ${candidate}"
            failed=1
            continue
        fi
        if is_elf_magic "${candidate}"; then
            if validate_elf_header "${candidate}"; then
                printf '%s\0' "${candidate}" >>"${out}"
            else
                failed=1
            fi
        elif is_archive "${candidate}"; then
            printf '%s\0' "${candidate}" >>"${out}"
        else
            case "${candidate}" in
                *.o|*.a|*.so|*.so.*)
                    fail "artifact-shaped file is neither valid ELF nor GNU archive: ${candidate}"
                    failed=1
                    ;;
            esac
        fi
    done <"${all}"
    rm -f "${all}"
    return "${failed}"
}

scan_paths() {
    local path artifact canonical key container_count=0 failed=0 manifest
    local -a artifacts=()
    declare -A seen=()
    SCANNED_UNITS=0
    manifest="$(mktemp)" || return 1
    for path in "$@"; do
        collect_scannables "${path}" "${manifest}" || failed=1
    done
    while IFS= read -r -d '' artifact; do
        if ! canonical="$(readlink -f "${artifact}")"; then
            fail "could not resolve artifact path: ${artifact}"
            failed=1
            continue
        fi
        if ! key="$(stat -Lc '%d:%i' "${canonical}")"; then
            fail "could not stat artifact: ${canonical}"
            failed=1
            continue
        fi
        if [ -z "${seen[${key}]+x}" ]; then
            seen[${key}]=1
            artifacts+=("${canonical}")
        fi
    done <"${manifest}"
    rm -f "${manifest}"

    [ "${failed}" -eq 0 ] || {
        fail "artifact discovery/validation failed under: $*"
        return 1
    }
    for artifact in "${artifacts[@]}"; do
        container_count=$((container_count + 1))
        scan_one "${artifact}" || failed=1
    done

    [ "${container_count}" -gt 0 ] || {
        fail "no ELF artifacts or archives found under: $*"
        return 1
    }
    [ "${failed}" -eq 0 ] || {
        fail "found instructions above x86-64-v2 in ${container_count} distinct file container(s) / ${SCANNED_UNITS} ELF object(s) or member(s)"
        return 1
    }
    echo "PASS: x86-64-v2 ISA scan - ${container_count} distinct file container(s), ${SCANNED_UNITS} ELF object(s)/archive member(s), no forbidden encodings or mnemonics"
}

self_test() {
    local tmp name archive_out classifier_out rc tool real_tool
    tmp="$(mktemp -d)" || return 1
    trap 'rm -rf "${tmp}"' RETURN

    cat >"${tmp}/baseline.S" <<'EOF'
.text
.globl baseline
baseline:
    ret
EOF
    cat >"${tmp}/bmi2.S" <<'EOF'
.text
.globl planted_bmi2
planted_bmi2:
    .byte 0xc4, 0xe2, 0x79, 0xf7, 0xcb
    ret
EOF
    cat >"${tmp}/prefixed-bmi2.S" <<'EOF'
.text
.globl planted_prefixed_bmi2
planted_prefixed_bmi2:
    .byte 0x67, 0xc4, 0xe2, 0x79, 0xf7, 0xcb
    ret
EOF
    cat >"${tmp}/xop.S" <<'EOF'
.text
.globl planted_xop
planted_xop:
    .byte 0x8f, 0xe8, 0x68, 0xa2, 0xcb, 0x40
    ret
EOF
    cat >"${tmp}/rdrand.S" <<'EOF'
.text
.globl planted_rdrand
planted_rdrand:
    .byte 0x48, 0x0f, 0xc7, 0xf0
    ret
EOF
    cat >"${tmp}/rdpid.S" <<'EOF'
.text
.globl planted_rdpid
planted_rdpid:
    .byte 0xf3, 0x48, 0x0f, 0xc7, 0xf8
    ret
EOF
    cat >"${tmp}/movdiri.S" <<'EOF'
.text
.globl planted_movdiri
planted_movdiri:
    .byte 0x48, 0x0f, 0x38, 0xf9, 0x18
    ret
EOF
    cat >"${tmp}/movdir64b.S" <<'EOF'
.text
.globl planted_movdir64b
planted_movdir64b:
    .byte 0x66, 0x0f, 0x38, 0xf8, 0x03
    ret
EOF
    cat >"${tmp}/rdpru.S" <<'EOF'
.text
.globl planted_rdpru
planted_rdpru:
    .byte 0x0f, 0x01, 0xfd
    ret
EOF
    cat >"${tmp}/setssbsy.S" <<'EOF'
.text
.globl planted_setssbsy
planted_setssbsy:
    .byte 0xf3, 0x0f, 0x01, 0xe8
    ret
EOF
    cat >"${tmp}/apx-rex2.S" <<'EOF'
.text
.globl planted_apx_rex2
planted_apx_rex2:
    .byte 0xd5, 0x58, 0x01, 0xc8
    ret
EOF
    for name in baseline bmi2 prefixed-bmi2 xop rdrand rdpid movdiri movdir64b rdpru setssbsy apx-rex2; do
        cc -c "${tmp}/${name}.S" -o "${tmp}/${name}.o" || return 1
    done

    ar rcs "${tmp}/baseline.a" "${tmp}/baseline.o" || return 1
    ar rcs "${tmp}/mixed-bmi2.a" "${tmp}/baseline.o" "${tmp}/bmi2.o" || return 1
    ar rcT "${tmp}/baseline-thin.a" "${tmp}/baseline.o" || return 1
    ar rcT "${tmp}/mixed-bmi2-thin.a" "${tmp}/baseline.o" "${tmp}/bmi2.o" || return 1
    cp "${tmp}/baseline.o" "${tmp}/x(y).o" || return 1
    ar rcs "${tmp}/nested-name.a" "${tmp}/x(y).o" || return 1
    ar rcT "${tmp}/nested-name-thin.a" "${tmp}/x(y).o" || return 1
    mkdir "${tmp}/dup-a" "${tmp}/dup-b"
    cp "${tmp}/baseline.o" "${tmp}/dup-a/dup.o"
    cp "${tmp}/bmi2.o" "${tmp}/dup-b/dup.o"
    ar rcs "${tmp}/duplicate-members.a" "${tmp}/dup-a/dup.o" "${tmp}/dup-b/dup.o" || return 1

    for name in baseline.o baseline.a baseline-thin.a nested-name.a nested-name-thin.a; do
        scan_paths "${tmp}/${name}" >/dev/null || {
            echo "FAIL: x86-64-v2 ISA scanner self-test rejected baseline fixture ${name}" >&2
            return 1
        }
    done
    for name in bmi2 prefixed-bmi2 xop rdrand rdpid movdiri movdir64b rdpru setssbsy apx-rex2; do
        if scan_paths "${tmp}/${name}.o" >/dev/null 2>&1; then
            echo "FAIL: x86-64-v2 ISA scanner self-test accepted planted ${name}" >&2
            return 1
        fi
    done
    for name in mixed-bmi2.a mixed-bmi2-thin.a; do
        archive_out="$(scan_paths "${tmp}/${name}" 2>&1)"; rc=$?
        if [ "${rc}" -eq 0 ]; then
            echo "FAIL: x86-64-v2 ISA scanner self-test accepted planted archive ${name}" >&2
            return 1
        fi
        grep -q 'bmi2.o' <<<"${archive_out}" || {
            echo "FAIL: x86-64-v2 ISA scanner self-test did not name the bad member in ${name}" >&2
            return 1
        }
    done

    cp "${tmp}/baseline.o" "${tmp}/non-x86.o" || return 1
    python3 - "${tmp}/non-x86.o" <<'PY'
import sys
p = sys.argv[1]
data = bytearray(open(p, "rb").read())
data[18:20] = (3).to_bytes(2, "little")  # EM_386, not EM_X86_64
open(p, "wb").write(data)
PY
    if scan_paths "${tmp}/non-x86.o" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test accepted non-x86-64 ELF" >&2
        return 1
    fi
    mkdir "${tmp}/malformed-tree" "${tmp}/broken-tree"
    printf 'not an object\n' >"${tmp}/malformed-tree/bad.o"
    ln -s "${tmp}/does-not-exist.a" "${tmp}/broken-tree/broken.a"
    if scan_paths "${tmp}/malformed-tree" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test skipped malformed artifact-shaped file" >&2
        return 1
    fi
    if scan_paths "${tmp}/broken-tree" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test skipped broken artifact alias" >&2
        return 1
    fi
    if scan_paths "${tmp}/missing-tree" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test accepted missing scan root" >&2
        return 1
    fi

    mkdir "${tmp}/fake-bin"
    cat >"${tmp}/fake-bin/objdump" <<'EOF'
#!/usr/bin/env bash
exit 42
EOF
    chmod +x "${tmp}/fake-bin/objdump"
    if PATH="${tmp}/fake-bin:${PATH}" scan_paths "${tmp}/baseline.o" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test failed open when objdump failed" >&2
        return 1
    fi
    cat >"${tmp}/fake-bin/objdump" <<'EOF'
#!/usr/bin/env bash
artifact="${!#}"
printf '%s:     file format elf64-x86-64\n' "${artifact}"
exit 0
EOF
    if PATH="${tmp}/fake-bin:${PATH}" scan_paths "${tmp}/baseline.o" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test accepted successful header-only objdump output" >&2
        return 1
    fi
    cat >"${tmp}/fake-bin/objdump" <<'EOF'
#!/usr/bin/env bash
artifact="${!#}"
printf '%s:     file format elf64-x86-64\n' "${artifact}"
printf '   0: 0f                                               %s\n' "${FF_FAKE_MNEMONIC-}"
exit 0
EOF
    for name in '# comment' '; comment' '// comment' '.byte 0x0f' '(bad)' ''; do
        archive_out="$(FF_FAKE_MNEMONIC="${name}" PATH="${tmp}/fake-bin:${PATH}" \
            scan_paths "${tmp}/baseline.o" 2>&1)"; rc=$?
        if [ "${rc}" -eq 0 ]; then
            echo "FAIL: x86-64-v2 ISA scanner self-test accepted lexical/pseudo mnemonic '${name}'" >&2
            return 1
        fi
        grep -qE 'invalid mnemonic token|pseudo-disassembly token|unparseable mnemonic' \
            <<<"${archive_out}" || {
            echo "FAIL: x86-64-v2 ISA scanner self-test rejected '${name}' for the wrong reason" >&2
            return 1
        }
    done
    cat >"${tmp}/fake-bin/objdump" <<'EOF'
#!/usr/bin/env bash
cat <<'OUT'
baseline.o:     file format elf64-x86-64
   0: c3                                               ret
bmi2.o:     file format elf64-x86-64
OUT
exit 0
EOF
    if PATH="${tmp}/fake-bin:${PATH}" scan_paths "${tmp}/mixed-bmi2.a" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test accepted partial archive disassembly" >&2
        return 1
    fi
    cat >"${tmp}/fake-bin/objdump" <<'EOF'
#!/usr/bin/env bash
cat <<'OUT'
dup.o:     file format elf64-x86-64
   0: c3                                               ret
OUT
exit 0
EOF
    if PATH="${tmp}/fake-bin:${PATH}" scan_paths "${tmp}/duplicate-members.a" >/dev/null 2>&1; then
        echo "FAIL: x86-64-v2 ISA scanner self-test collapsed duplicate archive-member names" >&2
        return 1
    fi

    mkdir "${tmp}/fake-delimiter-bin"
    cat >"${tmp}/fake-delimiter-bin/readelf" <<'EOF'
#!/usr/bin/env bash
artifact="${!#}"
printf 'File: %s(x(y).o\n' "${artifact}"
printf '  [ 1] .text PROGBITS 0000000000000000 000040 000001 00 AX 0 0 1\n'
exit 0
EOF
    chmod +x "${tmp}/fake-delimiter-bin/readelf"
    archive_out="$(PATH="${tmp}/fake-delimiter-bin:${PATH}" \
        scan_paths "${tmp}/nested-name.a" 2>&1)"; rc=$?
    if [ "${rc}" -eq 0 ] || ! grep -q 'malformed readelf archive delimiter' <<<"${archive_out}"; then
        echo "FAIL: x86-64-v2 ISA scanner self-test accepted/misdiagnosed malformed archive delimiter" >&2
        return 1
    fi

    mkdir "${tmp}/fake-locale-bin"
    for tool in ar readelf objdump as; do
        real_tool="$(command -v "${tool}")" || return 1
        cat >"${tmp}/fake-locale-bin/${tool}" <<EOF
#!/usr/bin/env bash
[ "\${LC_ALL:-}" = "C" ] || { printf 'missing LC_ALL=C for ${tool}\n' >&2; exit 97; }
exec "${real_tool}" "\$@"
EOF
        chmod +x "${tmp}/fake-locale-bin/${tool}"
    done
    PATH="${tmp}/fake-locale-bin:${PATH}" scan_paths \
            "${tmp}/baseline.o" "${tmp}/nested-name.a" >/dev/null || {
        echo "FAIL: x86-64-v2 ISA scanner self-test did not locale-pin every parsed binutils invocation" >&2
        return 1
    }

    mkdir "${tmp}/fake-classifier-bin"
    cat >"${tmp}/fake-classifier-bin/as" <<'EOF'
#!/usr/bin/env bash
[ "${LC_ALL:-}" = "C" ] || exit 97
printf 'as: Error: synthetic PN-6 unmatched diagnostic\n' >&2
exit 1
EOF
    chmod +x "${tmp}/fake-classifier-bin/as"
    classifier_out="$(PATH="${tmp}/fake-classifier-bin:${PATH}" \
        scan_paths "${tmp}/baseline.o" 2>&1)"; rc=$?
    if [ "${rc}" -eq 0 ] || ! grep -q 'unmatched GNU as diagnostic' <<<"${classifier_out}" \
            || ! grep -q 'synthetic PN-6 unmatched diagnostic' <<<"${classifier_out}"; then
        echo "FAIL: x86-64-v2 ISA scanner self-test did not close genuine unmatched PN-6 diagnostic" >&2
        return 1
    fi

    echo "PASS: x86-64-v2 ISA scanner self-test - locale-pinned GNU-as v2 classification is lexical/fail-closed; baseline ELF and regular/thin archives (including nested-parenthesis member names) accepted; VEX/BMI2/APX-REX2, XOP, RDRAND/RDPID/RDPRU, MOVDIRI/MOVDIR64B, CET SETSSBSY, and bad members rejected; malformed/broken/missing/non-x86, objdump failure/comment/pseudo/empty/header-only/partial/duplicate/malformed-delimiter output, and genuine unmatched PN-6 diagnostics closed"
}

require_tools || exit 1
if [ "${SELF_TEST}" -eq 1 ]; then
    self_test || exit 1
fi
[ "$#" -gt 0 ] || {
    [ "${SELF_TEST}" -eq 1 ] && exit 0
    echo "usage: $0 [--self-test] <ELF-archive-or-directory> [...]" >&2
    exit 2
}
scan_paths "$@"
