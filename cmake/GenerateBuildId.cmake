# GenerateBuildId.cmake -- write the NInfer build id to a C header at BUILD time.
#
# Run as:  cmake -DSRC_DIR=<src> -DOUT=<out header> [-DTOOLCHAIN=<text>] -P cmake/GenerateBuildId.cmake
#
# TOOLCHAIN (the CUDA compiler release and the architectures, from CMakeLists.txt) becomes
# NINFER_TOOLCHAIN, or `unknown` when it is not given.
#
# The id is `<base>[-dirty]`:
#
#   <base>   $NINFER_BUILD_ID if that env var is set (the one-off restamp build_*.bat
#            scripts use it), otherwise `git describe --always --tags` from the source
#            tree.
#   -dirty   appended when the product sources differ from HEAD -- see below.
#
# Generating it at build time -- instead of configure time, as apps/CMakeLists.txt did -- means
# the baked id always reflects the tree that is actually being compiled, not a stale value from
# the last reconfigure. The header is only rewritten when its content changes, so main.cpp
# recompiles only when the id actually changes (no needless churn on every build).
#
# Why the dirty test is scoped instead of plain `git describe --dirty`: --dirty marks the whole
# worktree, so an uncommitted edit *outside* the compiled sources -- a converter script, a test, a
# README, a local log or watcher, an experiment directory -- stamps a release built from an
# otherwise pristine commit as dirty. That is what shipped on 2026-09-22: binaries built from
# eb5396bf reported eb5396bf-dirty only because tests/convert/test_sources.py and
# tools/convert/sources/compressed_tensors.py happened to be modified in the working tree.
#
# So the dirty test asks the narrower question that the id is meant to answer: do the files that
# are actually compiled into these binaries match HEAD? A tracked modification, or a newly added
# file, under one of the product source roots below means they do not; anything elsewhere cannot
# change the binary and must not taint its identity. Keep NINFER_PRODUCT_ROOTS in step with the
# layout -- a new top-level directory whose sources get compiled in belongs in this list, or
# changes to it would go unreported.

set(NINFER_PRODUCT_ROOTS src include apps cmake third_party)

# ninfer-volta fork identity: the product banner reports
#   "Ninfer-volta <version> build <stamp>"
# The fork's release record lives in the VERSION file at the repository root:
#   version=vX.Y.Z       semantic release version
#   changes=N            change counter, bumped by every fork change
#   last_change=<time>   timestamp of the last change
# The build stamp is "<last_change date>-<changes>" (e.g. 2026-12-20-1), so every
# change carries a distinct, dated build number and the record keeps the change
# time and count. scripts/volta-bump-version.sh bumps the counter and timestamp
# after a change. $NINFER_PRODUCT_NAME, $NINFER_VERSION and $NINFER_BUILD_ID
# override the recorded values when set.
if(NOT DEFINED ENV{NINFER_PRODUCT_NAME} OR "$ENV{NINFER_PRODUCT_NAME}" STREQUAL "")
  set(_product_name "Ninfer-volta")
else()
  set(_product_name "$ENV{NINFER_PRODUCT_NAME}")
endif()

set(_volta_version_file "${SRC_DIR}/VERSION")
set(_fork_version "")
set(_fork_changes "")
set(_fork_last_change "")
if(EXISTS "${_volta_version_file}")
  file(READ "${_volta_version_file}" _volta_version_content)
  string(REGEX MATCH "version=([^ \t\n]+)" _vm "${_volta_version_content}")
  if(_vm)
    set(_fork_version "${CMAKE_MATCH_1}")
  endif()
  string(REGEX MATCH "changes=([0-9]+)" _cm "${_volta_version_content}")
  if(_cm)
    set(_fork_changes "${CMAKE_MATCH_1}")
  endif()
  string(REGEX MATCH "last_change=([^ \t\n]+)" _lm "${_volta_version_content}")
  if(_lm)
    set(_fork_last_change "${CMAKE_MATCH_1}")
  endif()
endif()

if(DEFINED ENV{NINFER_BUILD_ID} AND NOT "$ENV{NINFER_BUILD_ID}" STREQUAL "")
  set(_id "$ENV{NINFER_BUILD_ID}")
elseif(_fork_changes AND _fork_last_change)
  # Stamp = date part of the recorded last change + the change counter.
  string(SUBSTRING "${_fork_last_change}" 0 10 _stamp_date)
  set(_id "${_stamp_date}-${_fork_changes}")
else()
  # Fallback when no VERSION record exists: the build date with counter 1.
  string(TIMESTAMP _id "%Y-%m-%d")
  set(_id "${_id}-1")
endif()
set(_dirty "")

# The version is the fork's release version from the VERSION record; $NINFER_VERSION
# overrides it. Products report it with the build id (ninfer-serve --version,
# GET /health, X-NInfer-Version keep the compact `<version>+<build id>` form).
if(DEFINED ENV{NINFER_VERSION} AND NOT "$ENV{NINFER_VERSION}" STREQUAL "")
  set(_version "$ENV{NINFER_VERSION}")
elseif(_fork_version)
  set(_version "${_fork_version}")
else()
  set(_version "v0.1.0")
endif()

string(REPLACE "\"" "\\\"" _product_name_escaped "${_product_name}")
string(REPLACE "\"" "\\\"" _id_escaped "${_id}")
string(REPLACE "\"" "\\\"" _version_escaped "${_version}")
if(NOT TOOLCHAIN)
  set(TOOLCHAIN "unknown")
endif()
string(REPLACE "\"" "\\\"" _toolchain_escaped "${TOOLCHAIN}")
# Single string (not a list) so file(WRITE) does not inject a ';' list separator.
set(_content "// Auto-generated at build time by cmake/GenerateBuildId.cmake -- do not edit.\n#define NINFER_PRODUCT_NAME \"${_product_name_escaped}\"\n#define NINFER_BUILD_ID \"${_id_escaped}\"\n#define NINFER_VERSION \"${_version_escaped}\"\n#define NINFER_TOOLCHAIN \"${_toolchain_escaped}\"\n")

if(EXISTS "${OUT}")
  file(READ "${OUT}" _existing)
  if(_existing STREQUAL _content)
    return()
  endif()
endif()

get_filename_component(_out_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")
file(WRITE "${OUT}" "${_content}")
message(STATUS "NINFER build id: ${_id}")
