"""The declarative CLI option spec: option string, help page, checks, parse loop.

The spec is a value and the parse returns one. Not a byte of what reaches a
terminal may change, so every rendering rule below is kept exact, including
the ones that look like accidents - the help field trimmed at the front but
not the back, the option block that ends without a line break, the page that
leads with credits only sometimes.

``getopts`` has no standard-library equivalent worth the name: ``getopt`` and
``argparse`` both disagree with it about clustering, attached arguments and what
happens at ``--``. So it is implemented here, in silent mode.
"""

from __future__ import annotations

import dataclasses
import difflib
import os
import re
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

from medialib.lib import errorlog, resolutionlimit, runcontext, runlog, settings

# The C-locale [[:space:]] set. Python's str.strip() with no argument strips a
# great deal more than this, and a spec field is allowed to hold any of it.
_SPACE = " \t\n\v\f\r"

# The sentinel spec_field swaps in for an escaped pipe while it splits a line.
# A control character no help text carries.
_PIPE_HOLD = "\x01"

# A spec's own -A line, which the shared one then gives way to.
_OWN_A = re.compile(r"^A[ \t]*\|", re.M)

_ENTRY = re.compile(r"[a-zA-Z][ \t\n\v\f\r]*\|")

DEFAULT_CREDITS = "David Ernst"
DEFAULT_COLUMN = 20

# The -A, -v, -q and -x every command shares, worded once. The long names go
# into a spec's ``long`` field as they are; the option lines come from
# :func:`shared_option_lines`, which wraps them for the spec's own column. -x
# is the only one of the four that takes a value: name=value, repeatable,
# validated against the settings registry as the parse ends and applied to
# this process's environment, where the settings are read from.
SHARED_LONG = "A:ai v:verbose q:quiet x:set"
_SHARED_HELP = (
    ("A", "", "Let language models help (docs/models.md). Without -A no "
          "step asks one; the commands this one starts are handed it."),
    ("v", "", "Also say why each item was handled the way it was, and on a "
          "failure print the tool's whole output rather than its last lines."),
    ("q", "", "Print errors only - no progress and no warnings."),
    ("x", "<name=value>",
          "Override a setting for this run, over the settings file; "
          "repeatable. A secret is refused - the settings file is where it "
          "goes. The settings page lists the names."),
)


class UsageError(Exception):
    """A refusal that ends the run: message, then the page, then the trailer.

    Raised rather than exited so a caller can render it on the stream the script
    used. ``message`` empty is the bare-page form content-census-bi prints.
    """

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class HelpRequested(Exception):
    """``-h``: the credits and the page on stdout, exit 0. Not an error."""

@dataclass
class Spec:
    """One script's declaration, the seven fields plus the four settings.

    ``retired`` names the options the command no longer has, each as (letter,
    long name, what to write instead), so that a script still using one is told
    the way out."""

    head: str = ""
    options: str = ""
    vars: str = ""
    flags: str = ""
    checks: str = ""
    long: str = ""
    tail: str = ""
    column: int = DEFAULT_COLUMN
    credits: str = DEFAULT_CREDITS
    no_args_with_credits: bool = True
    no_args_stream: str = "stdout"
    retired: tuple = ()


@dataclass
class Tables:
    """The lookup tables the parse loop reads, built once from the spec."""

    arg_flag: dict = field(default_factory=dict)
    repeat: dict = field(default_factory=dict)
    opt_regex: dict = field(default_factory=dict)
    has_arg: dict = field(default_factory=dict)
    check_kind: dict = field(default_factory=dict)
    check_label: dict = field(default_factory=dict)
    long_letter: dict = field(default_factory=dict)
    setting_override: dict = field(default_factory=dict)


@dataclass
class Result:
    """What a completed parse leaves behind."""

    values: dict = field(default_factory=dict)
    given: list = field(default_factory=list)
    positionals: list = field(default_factory=list)


def _lines(block: str) -> list[str]:
    """The lines of this value, split at the newlines.

    An empty block is one empty line and a block already ending in a newline
    gains a trailing empty line - which is exactly what ``split`` produces.
    """
    return block.split("\n")


def _entry_letter(line: str) -> str | None:
    """The option letter of a spec line, or None when the line is not an entry.

    The match is anchored at the front only, so anything at all may follow the
    pipe.
    """
    match = _ENTRY.match(line)
    return line[0] if match else None


def spec_field(line: str, which: int) -> str:
    """Field 2 (the placeholder) or 3 (the help) of a ``letter | arg | help`` line.

    Field 3 is the whole remainder, pipes and all. It is trimmed at the FRONT
    only - the help of a wrapped entry ends where the spec says it ends,
    trailing spaces included - while field 2 is trimmed at both.
    """
    held = line.replace("\\|", _PIPE_HOLD)
    parts = held.split("|", 2)
    parts += [""] * (3 - len(parts))
    if which == 2:
        return parts[1].replace(_PIPE_HOLD, "|").strip(_SPACE)
    if which == 3:
        return parts[2].replace(_PIPE_HOLD, "|").lstrip(_SPACE)
    return ""


def flag_tables(spec: Spec, tables: Tables | None = None) -> Tables:
    """The spec's flags and placeholders, read into the parse tables."""
    tables = tables or Tables()
    tables.arg_flag = {}
    tables.repeat = {}
    tables.opt_regex = {}
    tables.has_arg = {}
    for flag in spec.flags.split():
        if flag.startswith("arg:"):
            tables.arg_flag[flag[len("arg:"):]] = 1
        elif flag.startswith("repeat:"):
            tables.repeat[flag[len("repeat:"):]] = 1
        elif flag.startswith("optionalArg:"):
            rest = flag[len("optionalArg:"):]
            if rest:
                # rest[1] is the separating colon, skipped without being checked -
                # a malformed entry declares a regex, not an error.
                tables.opt_regex[rest[0]] = rest[2:]
        elif flag.startswith("override:"):
            # The option whose value overrides a setting, applied to this
            # process's environment as the parse ends; see parse().
            tables.setting_override[flag[len("override:"):]] = 1
    for line in _lines(spec.options):
        letter = _entry_letter(line)
        # The skip is a memo on "already known to take an argument", not on
        # "already seen": an entry that declares nothing is passed over, and a
        # later entry for the same letter still gets its say.
        if letter is None or letter in tables.has_arg:
            continue
        arg = spec_field(line, 2)
        # getopts gets a colon exactly when the help shows a <placeholder> or the
        # spec hides the argument. The [percent] form of an optionalArg does not
        # count: getopts cannot express an optional argument, so that flag is
        # declared bare and the word after it is claimed by hand.
        if ((len(arg) >= 2 and arg.startswith("<") and arg.endswith(">"))
                or letter in tables.arg_flag):
            tables.has_arg[letter] = 1
    return tables


def check_tables(spec: Spec, tables: Tables | None = None) -> Tables:
    """The spec's checks read into the kind and label tables.

    A letter named twice keeps the LAST entry, unlike the placeholder scan
    above which keeps the first; both rules stand because which one wins is
    not a decision this module makes.
    """
    tables = tables or Tables()
    tables.check_kind = {}
    tables.check_label = {}
    for line in _lines(spec.checks):
        letter = _entry_letter(line)
        if letter is None:
            continue
        tables.check_kind[letter] = spec_field(line, 2)
        tables.check_label[letter] = spec_field(line, 3)
    return tables


def long_pairs(spec: Spec) -> list[tuple]:
    """The ``letter:long-name`` pairs of the spec, in the order written."""
    out = []
    for pair in spec.long.split():
        letter, sep, name = pair.partition(":")
        if sep and name:
            out.append((letter, name))
    return out


def long_tables(spec: Spec, tables: Tables | None = None) -> Tables:
    """The long name a word may arrive as, mapped back to its letter.

    ``--help`` is answered whether or not the spec declares it, the way ``-h``
    already is: a script whose page does not document the flag still has it.
    """
    tables = tables or Tables()
    tables.long_letter = {"help": "h"}
    for letter, name in long_pairs(spec):
        tables.long_letter[name] = letter
    return tables


def build_tables(spec: Spec) -> Tables:
    """Both halves, in the order the parse builds them."""
    tables = Tables()
    flag_tables(spec, tables)
    check_tables(spec, tables)
    long_tables(spec, tables)
    return tables


_POS_INT = re.compile(r"[1-9][0-9]*")
_NON_NEG_INT = re.compile(r"0|[1-9][0-9]*")
# A number above 0, fractions allowed: 2, 0.5, 1.25.
_POS_NUM = re.compile(r"(0|[1-9][0-9]*)(\.[0-9]+)?")
_ANY_INT = re.compile(r"0|-?[1-9][0-9]*")


def validate(letter: str, value: str, tables: Tables) -> None:
    """Refuse a value that does not fit the option's declared kind.

    Every refusal is the same sentence with the kind's own clause in it, so no
    script phrases its own variant of "that is not a number", and the value is
    always quoted back.
    """
    kind = tables.check_kind.get(letter, "")
    if not kind:
        return
    label = tables.check_label.get(letter, "") or "value"

    if kind == "posInt":
        if _POS_INT.fullmatch(value):
            return
        wanted = "a whole number of 1 or more"
    elif kind == "resolution":
        if resolutionlimit.PATTERN.fullmatch(value):
            return
        wanted = resolutionlimit.WANTED
    elif kind == "posNum":
        if _POS_NUM.fullmatch(value) and float(value) > 0:
            return
        wanted = "a number above 0, a fraction allowed (e.g. 0.5)"
    elif kind == "nonNegNum":
        if _POS_NUM.fullmatch(value):
            return
        wanted = "a number of 0 or more, a fraction allowed (e.g. 0.5)"
    elif kind == "nonNegInt":
        if _NON_NEG_INT.fullmatch(value):
            return
        wanted = "a whole number of 0 or more"
    elif kind.startswith("int:") and ":" in kind[len("int:"):]:
        rest = kind[len("int:"):]
        low, _, high = rest.partition(":")
        # The bounds are read as arithmetic; the spec writes them, so a bound
        # that is not a number is a typo in the spec rather than input.
        if _ANY_INT.fullmatch(value) and _in_range(value, low, high):
            return
        wanted = f"a whole number between {low} and {high}"
    elif kind.startswith("enum:"):
        choices = kind[len("enum:"):]
        # The arms and the message are built from the same string, so the two
        # cannot come to disagree about what is accepted.
        if value in _enum_choices(choices):
            return
        wanted = "one of: " + choices.replace("|", ", ")
    else:
        # An unknown kind is a typo in the spec, not something a user typed.
        # Refusing every run over it is what makes it impossible to miss.
        raise UsageError(f'Internal: option -{letter} declares an unknown check "{kind}".')

    raise UsageError(f'The -{letter} {label} must be {wanted} (got "{value}").')


def _enum_choices(choices: str) -> list[str]:
    """The accepted words of an ``enum:`` kind.

    An empty kind accepts nothing at all, and that is not the same as
    accepting the empty string.
    """
    if not choices:
        return []
    return choices.split("|")


def _in_range(value: str, low: str, high: str) -> bool:
    try:
        return int(low) <= int(value) <= int(high)
    except ValueError:
        return False


def build_opt_string(spec: Spec, tables: Tables) -> str:
    """The getopts string: silent mode, one letter each, ``h`` always answered."""
    out = ""
    seen = set()
    for line in _lines(spec.options):
        letter = _entry_letter(line)
        if letter is None or letter in seen:
            continue
        seen.add(letter)
        out += letter + ":" if letter in tables.has_arg else letter
    # The scripts whose page does not document -h still answer it: the flag
    # prints the page and exits 0, only the line is missing from it.
    if "h" not in out:
        out = "h" + out
    return ":" + out


def _option_field(letter: str, long_name: str, arg: str) -> str:
    """The left-hand column of one option line: the letter, its long form if it
    has one, then the placeholder."""
    field = f"    -{letter}"
    if long_name:
        field += f", --{long_name}"
    if arg:
        field += " " + arg
    return field


def option_column(spec: Spec) -> int:
    """Where the help text of every option line starts: what the spec declares.

    It is NOT widened to fit the long forms, though that was the first thing
    tried. Every help text in every spec is wrapped to fit 80 columns at that
    script's own column, so moving the column right pushed all seventeen pages
    past 80 - up to 102. A field too wide for the column takes its own line
    instead, which is what the renderer already did for convertVideo's -g and
    what argparse does with a long invocation. Pages get taller; none gets wider,
    and not one authored line of help had to be re-wrapped.
    """
    return spec.column


def render_options(spec: Spec) -> str:
    """The spec's option lines, column-aligned, as one block with no final break.

    Only an entry's FIRST line is aligned; a wrapped line is the spec's own text
    and is emitted where it stands, as is any line that is not an entry at all.
    An entry with an empty help renders nothing while still feeding the option
    string. The line breaks go BETWEEN things that were emitted, which is what
    keeps a leading note line from starting the block with one.
    """
    out = ""
    emitted = False
    column = option_column(spec)
    longs = dict(long_pairs(spec))
    for line in _lines(spec.options):
        if not line:
            continue
        letter = _entry_letter(line)
        if letter is not None:
            help_text = spec_field(line, 3)
            if not help_text:
                continue
            if emitted:
                out += "\n"
            field_text = _option_field(letter, longs.get(letter, ""),
                                       spec_field(line, 2))
            if len(field_text) < column:
                out += field_text + " " * (column - len(field_text)) + help_text
            else:
                out += field_text + "\n" + " " * max(column, 0) + help_text
            emitted = True
        else:
            if emitted:
                out += "\n"
            out += line
            emitted = True
    return out


def page(spec: Spec) -> str:
    """The whole help page: head, the option block, then the tail verbatim.

    The head and the block are joined by one line break, and only when there is
    a block to join; the tail brings its own leading break, because what follows
    the last option line in the page is the tail's business, not the renderer's.
    """
    options = render_options(spec)
    if options:
        rendered = spec.head + "\n" + options if spec.head else options
    else:
        rendered = spec.head
    return rendered + spec.tail


def usage_error_text(spec: Spec, message: str = "") -> str:
    """The usage error, to stderr, byte for byte.

    With no message it is the page led by one blank line.
    """
    lead = f"{message}\n\n" if message else "\n"
    return f"{lead}{page(spec)}\n\nNothing was changed.\n"


def no_args_text(spec: Spec) -> str:
    """The no-argument print: the credits, then the page, unless the script said not."""
    if spec.no_args_with_credits:
        return f"{spec.credits}\n\n{page(spec)}\n"
    return page(spec) + "\n"


# The last line of every ``-h`` print, and only of that one: the page a refusal
# or a bare run prints stays the page.
AGENTS_LINE = 'AI agents: see README, "Using with AI agents"'


def help_text(spec: Spec) -> str:
    """The ``-h`` print, which always leads with the credits and ends with
    :data:`AGENTS_LINE`, a blank line before it."""
    body = page(spec)
    gap = "\n" if body.endswith("\n") else "\n\n"
    return f"{spec.credits}\n\n{body}{gap}{AGENTS_LINE}\n"


def missing_dir_text(spec: Spec, directory: str) -> str:
    """The input-folder refusal."""
    return f'Directory "{directory}" does not exist.\n\n{page(spec)}\n'


def refuse_usage(spec: Spec, message: str = "") -> None:
    """The usage error written to stderr and kept in the run's error log."""
    sys.stderr.write(usage_error_text(spec, message))
    errorlog.record("usage", message or "the command line was refused",
                    stack=False)


def refuse_instructions(spec: Spec, result: Result, used: bool,
                        needs: str) -> bool:
    """Whether a -P typed for a run that has no use for it was refused, saying
    what it ``needs``. A text the run was handed is not the user's mistake."""
    if used or "P" not in result.given:
        return False
    refuse_usage(spec, "-P (your own instructions for the model) %s." % needs)
    return True


def refuse_missing_dir(spec: Spec, directory: str) -> None:
    """The input-folder refusal written to stderr and kept in the run's error
    log, naming the folder that is not there."""
    sys.stderr.write(missing_dir_text(spec, directory))
    errorlog.record("input-missing",
                    'Directory "%s" does not exist.' % directory,
                    files=[directory], stack=False)


def shared_option_lines(column: int, own: str = "") -> str:
    """The shared -A, -v, -q and -x option lines, wrapped to 80 columns at
    ``column``.

    A spec appends this to its own ``options`` and :data:`SHARED_LONG` to its
    ``long``, so every command's page words the four the same way. Wrapped
    here and not written out because a continuation line is emitted as it
    stands, and each spec has its own column to indent it to. A letter in
    ``own`` is left out: the spec words that one itself.
    """
    lines = []
    for letter, placeholder, help_text in _SHARED_HELP:
        if letter in own:
            continue
        wrapped = textwrap.wrap(help_text, width=80 - column)
        lines.append(f"{letter} | {placeholder} | {wrapped[0]}")
        lines.extend(" " * column + rest for rest in wrapped[1:])
    return "\n".join(lines) + "\n"


def with_shared_options(spec: Spec) -> Spec:
    """``spec`` with the shared -A, -v, -q and -x added: their lines at the end
    of its option block, their long names after its own. Every command's page is
    built through this, so the four read the same everywhere.

    -x declares a repeatable value in a variable of its own and marks its
    letter for the application :func:`parse` makes at the end of it, so a
    command gets the override without saying anything about it.

    A command whose -A does more than let the background steps ask a model -
    adds chapters, picks a profile - writes its own -A line, which then
    stands in for the shared one."""
    options = spec.options if spec.options.endswith("\n") \
        else spec.options + "\n"
    own = "A" if _OWN_A.search(options) else ""
    flags = spec.flags + (" " if spec.flags else "") + "repeat:x override:x"
    return dataclasses.replace(
        spec, options=options + shared_option_lines(spec.column, own),
        long=(spec.long + " " + SHARED_LONG).strip(),
        vars=(spec.vars + " x:setValues").strip(),
        flags=flags)


def settle_verbosity(result: Result) -> int:
    """The verbosity this command line asked for, settled for the whole run.

    Neither flag keeps the level the run was handed: a command another one
    started says as much as its parent, which is how a quiet run stays quiet
    all the way down. Both at once is refused rather than one silently
    winning: whichever the user meant, the other was typed by mistake.

    -v settles the console's clock as well: the run's lines then carry the
    time they were said, so which step is the slow one reads off the output.

    -A is settled here too, for the same reason: what a command another one
    started may ask a language model is what its parent may. So is what -P
    tells the models, in a command that takes it as "instructions".
    """
    if "A" in result.given:
        runcontext.settle(runcontext.AI_VARIABLE, "1")
    if "P" in result.given and "instructions" in result.values:
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE,
                          (result.values["instructions"] or "").strip())
    verbose = "v" in result.given
    quiet = "q" in result.given
    if verbose and quiet:
        raise UsageError("Options -v and -q cannot be used together")
    if not (verbose or quiet):
        return runlog.verbosity()
    level = runlog.VERBOSE if verbose else runlog.QUIET
    runlog.settle_verbosity(level)
    if verbose:
        # A run that says why is a run whose lines need a clock: which step
        # is the slow one is a guess without the time a step was said. The
        # variable, not the level, is what stamps the console.
        runcontext.settle("LOG_TIMESTAMPS", "1")
    return level


def args_out_of_range(count: int, minimum: int, maximum: int | None) -> bool:
    """The post-parse gate: is this positional count outside [min, max]?

    ``maximum`` None is no upper limit.
    """
    return count < minimum or (maximum is not None and count > maximum)


def path_arguments(spec: Spec, words: list[str], least: int,
                   most: int) -> list[str] | None:
    """A command's path arguments made absolute, or None once the command line
    has been refused.

    Absolute here, at the door, so nothing later depends on the folder a phase
    happens to run in, and no name opening on a dash or holding a colon reaches
    a tool that would read it as an option or a protocol. More words than the
    command takes are refused rather than dropped: a path with a space in it
    that was not quoted arrives as two, and the run would write to the wrong
    place.
    """
    if len(words) < least:
        sys.stdout.write(no_args_text(spec))
        return None
    if len(words) > most:
        refuse_usage(spec, "Too many arguments: at most %d expected, got %d "
                     "(%s).\nPut quotes around a path that holds a space."
                     % (most, len(words),
                        ", ".join('"%s"' % word for word in words)))
        return None
    if "" in words:
        refuse_usage(spec, "An empty path was given.")
        return None
    return [os.path.abspath(word) for word in words]


class _Getopts:
    """``getopts`` in silent mode, over one list of words.

    Silent mode is the leading colon in the option string: an unknown letter
    comes back as ``?`` and a missing argument as ``:``, both with the offending
    letter in OPTARG, and nothing is printed. The character offset inside a
    cluster is state getopts keeps privately and resets whenever OPTIND is
    assigned, so it lives here beside OPTIND rather than being derived from it.
    """

    def __init__(self, optstring: str, args: list[str]) -> None:
        self.args = args
        self.optind = 1
        self._offset = 0
        self._takes_arg = set()
        self._known = set()
        body = optstring[1:] if optstring.startswith(":") else optstring
        index = 0
        while index < len(body):
            letter = body[index]
            index += 1
            if index < len(body) and body[index] == ":":
                self._takes_arg.add(letter)
                index += 1
            self._known.add(letter)

    def _done(self) -> None:
        """What getopts does to OPTIND on the call that finds no more options.

        It CLAMPS it to one past the last argument. That is not housekeeping: the
        optional-argument branch advances OPTIND by hand to claim the word it
        took, and when that word was the last one the claim would put OPTIND two
        past the end - where the next getopts pulls it back. The whole parse
    depends on it, because the loop then shifts by OPTIND-1 and a shift
    larger than the argument count would silently do nothing and leave the
    option word to be collected a second time, as a positional.
        """
        self.optind = min(self.optind, len(self.args) + 1)

    def next(self) -> tuple | None:
        """The next (letter, optarg), or None once the options are used up."""
        if self._offset == 0:
            if self.optind > len(self.args):
                self._done()
                return None
            word = self.args[self.optind - 1]
            if word == "--":
                self.optind += 1
                self._done()
                return None
            if not word.startswith("-") or word == "-":
                self._done()
                return None
            self._offset = 1
        word = self.args[self.optind - 1]
        letter = word[self._offset]
        self._offset += 1
        exhausted = self._offset >= len(word)
        if exhausted:
            self._offset = 0
            self.optind += 1
        if letter == ":" or letter not in self._known:
            return ("?", letter)
        if letter not in self._takes_arg:
            return (letter, "")
        if not exhausted:
            # Attached: "-j4" and "-xj4" both hand over what is left of the word.
            optarg = word[self._offset:]
            self._offset = 0
            self.optind += 1
            return (letter, optarg)
        if self.optind > len(self.args):
            return (":", letter)
        optarg = self.args[self.optind - 1]
        self.optind += 1
        return (letter, optarg)

    def peek(self) -> str:
        """The word OPTIND names now, empty when it names none.

        Mid-cluster this is the cluster's own word, because OPTIND has not moved
        off it yet - which is what makes ``-th`` claim ``-th`` as -t's optional
        argument if the regex lets it.
        """
        if 1 <= self.optind <= len(self.args):
            return self.args[self.optind - 1]
        return ""


def _short_claims_next(word: str, tables: Tables, following: str) -> bool:
    """Does this short-option word claim the word after it as its argument?

    The cluster is read the way getopts reads it: the first letter that takes an
    argument ends it, and if anything is left in the word that IS the argument.
    An optional-argument letter claims the next word only when its regex matches
    it, which is the same test the parse loop makes.
    """
    for index in range(1, len(word)):
        letter = word[index]
        if letter in tables.has_arg:
            return index + 1 >= len(word)
        regex = tables.opt_regex.get(letter)
        if regex is not None:
            return index + 1 >= len(word) and bool(re.search(regex, following))
    return False


def _unknown(spec: Spec, option: str) -> str:
    for letter, name, instead in spec.retired:
        if option in ("-" + letter, "--" + name):
            return f"The option {option} is gone: use {instead}"
    return f"Unknown option: {option}"


def _expand_long(words: list[str], spec: Spec, tables: Tables) -> list[str]:
    """Rewrite every ``--name`` word into the letter it stands for.

    Long options are a layer ON TOP of getopts rather than a second parser: a
    word is translated here and the loop below sees the short form it always saw,
    so there is one set of rules about clustering, attached arguments and ``--``
    rather than two that can disagree.

    Two kinds of word are passed through untouched, because neither is an option
    being named: everything after a literal ``--``, and a word that is some
    option's ARGUMENT. The second is why this walk has to know which options take
    one - ``-p --weird`` hands "--weird" to -p, and always has.
    """
    out: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if word == "--":
            out.append(word)
            out.extend(words[index:])
            return out
        if not word.startswith("-") or word == "-":
            out.append(word)
            continue
        if not word.startswith("--"):
            out.append(word)
            # No word to claim is a MISSING argument, which the loop below
            # reports; inventing an empty one here would hide it.
            if index < len(words) and _short_claims_next(word, tables,
                                                        words[index]):
                out.append(words[index])
                index += 1
            continue
        name, sep, value = word[2:].partition("=")
        letter = tables.long_letter.get(name)
        if letter is None:
            raise UsageError(_unknown(spec, f"--{name}"))
        regex = tables.opt_regex.get(letter)
        out.append("-" + letter)
        if not sep:
            # The word after it, when there is one, is that option's argument and
            # travels with it; when there is none the loop below says so.
            if index < len(words) and (
                    letter in tables.has_arg
                    or (regex is not None
                        and re.search(regex, words[index]))):
                out.append(words[index])
                index += 1
            continue
        # --name=value. An option that takes no argument has nowhere to put one,
        # and saying so is better than dropping it or reading it as a positional.
        if letter not in tables.has_arg and regex is None:
            raise UsageError(f"Option --{name} takes no argument")
        if regex is not None and not re.search(regex, value):
            raise UsageError(f'Option --{name} does not take "{value}"')
        out.append(value)
    return out


def parse(
    spec: Spec,
    argv: list[str],
    on_opt: Callable[[str, str], None] | None = None,
) -> Result:
    """The one parse loop, over a copy of the command line.

    getopts on its own stops at the first word that is not an option, so the
    options would have to come first. Nobody types a command that way once they
    have typed it already and now want a flag on the end, so the loop is
    RESTARTED after each positional it collects until the line is used up. A
    literal ``--`` still ends the options for good, which is how a positional
    beginning with a dash stays reachable.
    """
    tables = build_tables(spec)
    optstring = build_opt_string(spec, tables)
    result = Result()
    # Every target exists before the loop runs, empty: a repeat option appends
    # to an array that has to be there already, and a scalar the command line
    # never mentions still has to be readable afterwards. The FIRST pair naming
    # a variable decides whether it is a list, which is the same rule the
    # assignment below follows.
    for letter, name in var_pairs(spec):
        if name not in result.values:
            result.values[name] = [] if letter in tables.repeat else ""

    remaining = _expand_long(list(argv), spec, tables)
    positionals: list[str] = []
    while remaining:
        state = _Getopts(optstring, remaining)
        while True:
            got = state.next()
            if got is None:
                break
            _one_option(spec, tables, result, state, got, on_opt)
        end_of_options = state.optind > 1 and remaining[state.optind - 2] == "--"
        remaining = remaining[state.optind - 1:]
        if end_of_options:
            positionals.extend(remaining)
            break
        if not remaining:
            break
        positionals.append(remaining[0])
        remaining = remaining[1:]
    for letter in tables.setting_override:
        name = _variable_for(spec, letter)
        if name is not None:
            for value in result.values.get(name, ()):
                _apply_setting_override(value)
    result.positionals = positionals
    return result


def read_command_line(
    spec: Spec,
    argv: list[str],
    minimum: int = 0,
    maximum: int | None = None,
    on_opt: Callable[[str, str], None] | None = None,
) -> tuple[Result | None, int]:
    """The command line parsed and its shared options settled, or None and the
    status to exit with - the help page, a refusal or, with fewer or more than
    ``minimum`` to ``maximum`` positionals, the usage page already printed."""
    try:
        result = parse(spec, argv, on_opt)
        settle_verbosity(result)
    except HelpRequested:
        sys.stdout.write(help_text(spec))
        return None, 0
    except UsageError as error:
        refuse_usage(spec, error.message)
        return None, 1
    if args_out_of_range(len(result.positionals), minimum, maximum):
        sys.stdout.write(no_args_text(spec))
        return None, 1
    return result, 0


def _variable_for(spec: Spec, letter: str) -> str | None:
    """The variable a letter assigns to: the first of its pairs, the same
    rule the assignment below follows."""
    for pair_letter, name in var_pairs(spec):
        if pair_letter == letter:
            return name
    return None


def _apply_setting_override(value: str) -> None:
    """One -x value, name=value: validated against the settings registry and
    written to this process's environment, where the settings are read from.

    The environment wins over the settings file - settings.load() set the
    file under what the environment already said - so a value applied here
    wins over the file without the file being edited. It lands before the
    command reads any of its settings, which is what makes it an override
    rather than a second settings source: a run reads nothing of its settings
    between its start and its parse.
    """
    name, sep, setting_value = value.partition("=")
    if not sep or not name:
        raise UsageError(f'The -x value must be name=value (got "{value}").')
    setting = settings.BY_NAME.get(name)
    if setting is None:
        near = difflib.get_close_matches(name, settings.BY_NAME, n=1)
        hint = f' - did you mean "{near[0]}"?' if near else ""
        raise UsageError(f'The -x setting "{name}" is not known{hint}.')
    if setting.secret:
        raise UsageError(
            f'The setting "{name}" is a secret and is not taken on the '
            f'command line - put it in the settings file instead.')
    os.environ[name] = setting_value


def _one_option(spec, tables, result, state, got, on_opt) -> None:
    """One getopts result: every exit a parse can take is owned here."""
    letter, arg = got
    if letter == "h":
        raise HelpRequested()
    if letter == ":":
        # Silent getopts: a missing argument arrives as ":" with the offending
        # letter in OPTARG, which is all the message needs.
        raise UsageError(f"Option -{arg} requires an argument")
    if letter == "?":
        raise UsageError(_unknown(spec, f"-{arg}"))

    if letter not in result.given:
        result.given.append(letter)
    regex = tables.opt_regex.get(letter)
    if regex is not None:
        # An optional argument getopts cannot express: the word the option is
        # followed by is claimed only when it is one, so a bare "-t" leaves the
        # default standing and "-t <inputDir>" leaves the directory where it was.
        following = state.peek()
        if re.search(regex, following):
            arg = following
            state.optind += 1
        else:
            arg = ""
    elif letter not in tables.has_arg:
        arg = "1"

    # Checked before the assignment and before the dispatch, so neither a
    # variable nor a script's own branch ever sees a value already refused. Only
    # a value somebody TYPED is checked: a flag carries none, and an optional
    # argument left unclaimed is empty, which means the default is standing
    # rather than that an empty string was given.
    if letter in tables.has_arg or regex is not None and arg:
        validate(letter, arg, tables)

    _assign(spec, result, letter, arg)
    if on_opt is not None:
        on_opt(letter, arg)


def var_pairs(spec: Spec) -> list[tuple]:
    """The ``letter:var`` pairs of the spec's vars, in the order they are written."""
    out = []
    for pair in spec.vars.split():
        letter, sep, name = pair.partition(":")
        if sep:
            out.append((letter, name))
    return out


def _assign(spec, result, letter: str, arg: str) -> None:
    """The plain assignment for this letter, if the spec declares one.

    The FIRST pair naming the letter wins and the loop stops there, so a letter
    written twice assigns once.
    """
    for pair_letter, name in var_pairs(spec):
        if pair_letter != letter:
            continue
        if isinstance(result.values.get(name), list):
            result.values[name].append(arg)
        else:
            result.values[name] = arg
        return
