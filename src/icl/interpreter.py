"""Independent interpreter for rendered program prompts.

It works only from the token sequence and the token layout constants, never from the generator's internal arrays or
its ``apply_meanings``, so it can catch generator and renderer bugs.
It parses every program in a prompt, executes it under each of the four meanings of the made-up command, and reports
what a correct reader of the prompt would conclude.
"""

from __future__ import annotations

from dataclasses import dataclass

from icl import programs as P

OPERATIONS = {
    "keep": lambda v, n: v,
    "set": lambda v, n: n,
    "add": lambda v, n: v + n,
    "diff": lambda v, n: abs(v - n),
}
MEANING_NAMES = ("keep", "set", "add", "diff")


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Statement:
    head: int  # variable token (assignment), operation token, or made-up command token
    target: int  # variable token
    number: int

    @property
    def is_assign(self) -> bool:
        return P.VAR_BASE <= self.head < P.NONCE_BASE and self.target == -1

    @property
    def is_nonce(self) -> bool:
        return self.head >= P.NONCE_BASE

    @property
    def op_name(self) -> str | None:
        if P.OP_TOKEN_BASE <= self.head < P.VAR_BASE:
            return MEANING_NAMES[self.head - P.OP_TOKEN_BASE]
        return None


@dataclass(frozen=True)
class Program:
    statements: tuple[Statement, ...]
    asked: int  # variable token
    shown: int | None  # answer token after the arrow (None if the prompt ends at the arrow)
    arrow_pos: int


@dataclass(frozen=True)
class Outcome:
    """Execution of one program under one meaning of the made-up command."""

    answer: int
    in_range: bool  # every intermediate value stayed in 0..MAX_VALUE


def parse(tokens: list[int]) -> list[Program]:
    """Parse BOS, then programs ``stmt* ? var > answer |``, stopping at padding."""
    if not tokens or tokens[0] != P.BOS:
        raise ParseError("prompt must start with BOS")
    out, stmts, i = [], [], 1
    n = len(tokens)
    while i < n and tokens[i] != P.PAD:
        t = tokens[i]
        if t == P.QUESTION:
            if i + 2 >= n or tokens[i + 2] != P.ARROW:
                raise ParseError(f"bad question at {i}")
            var = tokens[i + 1]
            if not P.VAR_BASE <= var < P.NONCE_BASE:
                raise ParseError(f"question asks a non-variable at {i}")
            shown = None
            if i + 4 < n:
                if tokens[i + 4] != P.END or not 0 <= tokens[i + 3] <= P.MAX_VALUE:
                    raise ParseError(f"bad answer at {i}")
                shown = tokens[i + 3]
            out.append(Program(tuple(stmts), var, shown, i + 2))
            stmts, i = [], i + P.QUESTION_LEN
            continue
        if i + 3 >= n or tokens[i + 3] != P.SEMI:
            raise ParseError(f"statement at {i} is not 4 tokens ending in ';'")
        num = tokens[i + 2]
        if not 0 <= num <= P.MAX_VALUE:
            raise ParseError(f"statement at {i} has a non-number operand")
        if tokens[i + 1] == P.ASSIGN:
            if not P.VAR_BASE <= t < P.NONCE_BASE:
                raise ParseError(f"assignment to a non-variable at {i}")
            stmts.append(Statement(t, -1, num))
        else:
            target = tokens[i + 1]
            if not P.VAR_BASE <= target < P.NONCE_BASE:
                raise ParseError(f"operation on a non-variable at {i}")
            if not (P.OP_TOKEN_BASE <= t < P.VAR_BASE or P.NONCE_BASE <= t < P.VOCAB_SIZE):
                raise ParseError(f"unknown operation token {t} at {i}")
            stmts.append(Statement(t, target, num))
        i += P.STMT_LEN
    if stmts:
        raise ParseError("statements after the last question")
    return out


def execute(program: Program, nonce_meaning: str) -> Outcome:
    env: dict[int, int] = {}
    in_range = True
    for s in program.statements:
        if s.is_assign:
            env[s.head] = s.number
            continue
        if s.target not in env:
            raise ParseError("operation on an unassigned variable")
        name = nonce_meaning if s.is_nonce else s.op_name
        env[s.target] = OPERATIONS[name](env[s.target], s.number)
        in_range &= 0 <= env[s.target] <= P.MAX_VALUE
    if program.asked not in env:
        raise ParseError("question about an unassigned variable")
    return Outcome(env[program.asked], in_range)


def nonce_tokens(programs: list[Program]) -> set[int]:
    return {s.head for p in programs for s in p.statements if s.is_nonce}


def consistent_meanings(program: Program) -> list[str]:
    """Meanings of the made-up command under which this program produces its shown answer."""
    return [m for m in MEANING_NAMES if execute(program, m).answer == program.shown]
