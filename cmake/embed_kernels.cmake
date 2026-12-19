# Concatenate the OpenCL kernel sources (IN, a ;-list, in order) into a C
# string header (OUT).
# SPDX-License-Identifier: Unlicense
set(content "")
foreach(f ${IN})
  file(READ "${f}" part)
  string(APPEND content "${part}\n")
endforeach()
string(REPLACE "\\" "\\\\" content "${content}")
string(REPLACE "\"" "\\\"" content "${content}")
string(REPLACE "\n" "\\n\"\n\"" content "${content}")
file(WRITE "${OUT}" "/* Generated from the OpenCL kernel sources. */\nstatic const char kernels_cl[] =\n\"${content}\";\n")
