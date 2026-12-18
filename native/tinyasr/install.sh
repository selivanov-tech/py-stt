#!/usr/bin/env bash
# Builds libtinyasr and fetches its models into the git-ignored .tinyasr/ (or $TINYASR_HOME).
#
#   install.sh all      build the library, then fetch the models     (make tinyasr)
#   install.sh build    build and install the library only
#   install.sh models   fetch and verify the models only
#   install.sh sample   fetch the public test clip                  (make tinyasr-sample)
#   install.sh check    rebuild from scratch and compare the bytes  (make tinyasr-check)
#
# Every download is pinned (tinyasr.lock) and checked by sha256, the .gz archive and the
# unpacked file both; a mismatch stops the script and installs nothing.
set -euo pipefail

CRATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CRATE/../.." && pwd)"
DEST="${TINYASR_HOME:-$ROOT/.tinyasr}"
LOCK="$CRATE/tinyasr.lock"
RUST_VERSION="1.100.1"

die() { echo "tinyasr: $*" >&2; exit 1; }
say() { echo "tinyasr: $*"; }

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

lock_value() { awk -v k="$1" '$1 == k { print $2; exit }' "$LOCK"; }

platform() { echo "$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"; }

lib_name() {
  case "$(uname -s)" in
    Darwin) echo "libtinyasr_c.dylib" ;;
    Linux) echo "libtinyasr_c.so" ;;
    *) die "unsupported OS $(uname -s)" ;;
  esac
}

installed_lib() { echo "$DEST/lib/libtinyasr.${1##*.}"; }

find_cargo() {
  CARGO_BIN="${CARGO:-$(command -v cargo || true)}"
  [ -n "$CARGO_BIN" ] && [ -x "$CARGO_BIN" ] || die "cargo not found. Install Rust with rustup
  (https://rustup.rs): rust-toolchain.toml then fetches Rust $RUST_VERSION by itself.
  Or point CARGO at a cargo binary: CARGO=/path/to/cargo make tinyasr"
  # run inside the crate, so a rustup cargo picks the toolchain of rust-toolchain.toml
  local version
  version="$(cd "$CRATE" && "$CARGO_BIN" --version 2>/dev/null || true)"
  case "$version" in
    "cargo $RUST_VERSION "*) ;;
    *) say "warning: expected cargo $RUST_VERSION, got '${version:-none}';" \
         "the build may work, but it is not the pinned toolchain" ;;
  esac
}

# Paths of the build machine would end up in panic messages inside the library, which
# makes the bytes depend on where the repo and the cargo cache live: remap them. On macOS
# the linker also writes the absolute build path as the library's install name: fix it.
build_into() {
  local target_dir="$1"
  local cargo_home="${CARGO_HOME:-$HOME/.cargo}"
  local flags="--remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$CRATE=/build"
  if [ "$(uname -s)" = Darwin ]; then
    flags="$flags -C link-arg=-Wl,-install_name,@rpath/libtinyasr.dylib"
  fi
  (
    cd "$CRATE"
    RUSTFLAGS="$flags" "$CARGO_BIN" build --release --locked --target-dir "$target_dir"
  )
}

cmd_build() {
  find_cargo
  local name built dst
  name="$(lib_name)"
  build_into "$DEST/target"
  built="$DEST/target/release/$name"
  dst="$(installed_lib "$name")"
  mkdir -p "$DEST/lib"
  cp "$built" "$dst.tmp" && mv "$dst.tmp" "$dst"
  say "library $dst"
  say "sha256 $(sha256 "$dst") ($(platform))"
}

# fetch URL SHA256 DEST [UNPACKED_SHA256]: download, verify, unpack .gz, verify, install
fetch() {
  local url="$1" want="$2" dst="$DEST/$3" want_unpacked="${4:-}"
  local final_sha="${want_unpacked:-$want}"
  if [ -f "$dst" ] && [ "$(sha256 "$dst")" = "$final_sha" ]; then
    say "ok $3"
    return
  fi
  mkdir -p "$DEST/downloads" "$(dirname "$dst")"
  local tmp="$DEST/downloads/$(basename "$url").part"
  say "downloading $url"
  curl -fsSL --retry 3 --proto '=https' -o "$tmp" "$url"
  local got
  got="$(sha256 "$tmp")"
  [ "$got" = "$want" ] || { rm -f "$tmp"; die "sha256 mismatch for $url: got $got, want $want"; }
  if [ -n "$want_unpacked" ]; then
    gzip -dc "$tmp" > "$dst.part"
    rm -f "$tmp"
    got="$(sha256 "$dst.part")"
    [ "$got" = "$want_unpacked" ] || { rm -f "$dst.part"; die "sha256 mismatch for unpacked $3: got $got, want $want_unpacked"; }
    mv "$dst.part" "$dst"
  else
    mv "$tmp" "$dst"
  fi
  say "installed $3"
}

cmd_models() {
  local repo rev
  repo="$(lock_value hf_repo)"
  rev="$(lock_value hf_rev)"
  [ -n "$repo" ] && [ -n "$rev" ] || die "hf_repo / hf_rev missing in $LOCK"
  while read -r kind sha path dst unpacked; do
    [ "$kind" = "model" ] || continue
    fetch "https://huggingface.co/$repo/resolve/$rev/$path" "$sha" "$dst" "$unpacked"
  done < "$LOCK"
}

cmd_sample() {
  while read -r kind sha url dst; do
    [ "$kind" = "sample" ] || continue
    fetch "$url" "$sha" "$dst"
  done < "$LOCK"
}

cmd_check() {
  find_cargo
  local name installed rebuilt a b
  name="$(lib_name)"
  installed="$(installed_lib "$name")"
  [ -f "$installed" ] || die "no installed library yet: run make tinyasr first"
  # Same target directory on purpose: Apple's linker mixes the build path into LC_UUID
  # (and so into the code signature), so builds in two different folders differ in
  # those bytes even when the code is identical.
  say "clean rebuild in $DEST/target"
  (cd "$CRATE" && "$CARGO_BIN" clean --release --target-dir "$DEST/target" -q)
  build_into "$DEST/target"
  rebuilt="$DEST/target/release/$name"
  a="$(sha256 "$installed")"
  b="$(sha256 "$rebuilt")"
  say "installed $a"
  say "rebuilt   $b"
  [ "$a" = "$b" ] || die "the clean rebuild is not byte-identical: the build is not reproducible here"
  say "reproducible: a clean rebuild gives the same bytes ($(platform))"
}

case "${1:-all}" in
  all) cmd_build; cmd_models ;;
  build) cmd_build ;;
  models) cmd_models ;;
  sample) cmd_sample ;;
  check) cmd_check ;;
  *) die "unknown command '$1' (all | build | models | sample | check)" ;;
esac
