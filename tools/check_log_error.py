#!/usr/bin/python3
# Copyright (C) [2022] by Cambricon, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to
# the following conditions:
#
# The above copyright notice and this permission notice shall self.tcp included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS self.tcp LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# pylint: disable=invalid-name, missing-class-docstring, missing-function-docstring
# pylint: disable=attribute-defined-outside-init

import sys
import re
import warnings

# Match against code with literals and comments masked. In particular, the '}'
# in a fmt placeholder is part of the message, not the end of a C++ block.
non_code = re.compile(
    r'//(?:\\\n|[^\n])*|/\*[\s\S]*?\*/|R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'
    r'|"(?:\\[\s\S]|[^"\\\n])*"|\'(?:\\[\s\S]|[^\'\\\n])*\''
)
error_statement = r'\b(?:LOG\s*\(\s*ERROR\s*\)|LOG_ERROR\s*\()[^;]*;'
success_after_error = re.compile(error_statement + r'[^}]*?\breturn\s+MLUOP_STATUS_SUCCESS\s*;')

#void func_name(.....) {
void_reg = r'void [*&\w]+\([^()]*\) \{'

# if (....) {
if_reg = 'if \([\S ]+\) \{'

#else {
else_reg = 'else \{'

#default: {
default_reg = 'default: \{'

#case xxxx : {
case_reg = 'case \w+: \{'

#func_name(...){}
func_reg = '\w+\([^\(\)]+\) \{'

map_ = {
    "if": if_reg,
    "else": else_reg,
    "case": case_reg,
    "default_reg": default_reg
}


def find_brace(msg, index):
    start = index
    end = -1
    st = []
    for i in range(index, len(msg)):
        if msg[i] == "{":
            st.append(i)
        if msg[i] == "}":
            if len(st) == 0:
                exit()
            st.pop()
            if len(st) == 0:
                end = i
                break
    if len(st) != 0:
        exit()
    return start, end


def blocks(code, pattern):
    end = 0
    for match in re.finditer(pattern, code):
        if match.start() >= end:
            _, closing_brace = find_brace(code, match.end() - 1)
            end = closing_brace + 1
            yield match.start(), end


def helper(code, source, pattern):
    for start, end in blocks(code, pattern):
        block = code[start:end]
        log = re.search(error_statement, block)
        if log is None:
            continue
        if not re.search(r'\breturn\b|\bMLUOP_STATUS_(?:NOT_INITIALIZED|ALLOC_FAILED|BAD_PARAM|'
                         r'INTERNAL_ERROR|ARCH_MISMATCH|EXECUTION_FAILED|NOT_SUPPORTED)\b',
                         block[log.end():]):
            warnings.warn('-- check the return value after the error log')
            warnings.warn('-- this is just a hint, if you confirm it is correct, you can ignore it')
            print(source[start:end])


def check(source):
    # Keep offsets aligned with the original source for diagnostics.
    code = non_code.sub(lambda match: re.sub(r'[^\n]', ' ', match.group()), source)
    for start, end in blocks(code, void_reg):
        code = code[:start] + ' ' * (end - start) + code[end:]

    matches = list(success_after_error.finditer(code))
    if matches:
        print("-- the return value is wrong")
        for match in matches:
            print(source[match.start():match.end()])

    for start, end in blocks(code, func_reg):
        for pattern in map_.values():
            helper(code[start:end], source[start:end], pattern)


def main():
    if sys.argv[1].endswith(".mlu") or sys.argv[1].endswith(".cpp"):
        print('check filename: %s.'%(sys.argv[1]))
        with open(sys.argv[1], 'r') as f:
            check(f.read())


if __name__ == "__main__":
    main()
