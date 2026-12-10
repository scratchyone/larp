# rage-psc

Decodes the RAGE parser (reflection) schema compiled into a title executable:
every reflected struct (name hash, size, alignment, base class), its members
(name hash, type, subtype, offset, init value), enum value tables, array
element, map key/value and struct-member types.

Nothing title-specific is stored in this tool. Layout facts and offsets are
found at run time from the executable you pass in: the registration function
is the call target that most often receives a struct record in `rcx`, and the
set-base function is the most common target of the `call base_getter; mov rdx,
rax; call ...` pattern inside getters. Names come only from dictionaries built
from files you point at (your own data files and the executable's own strings),
hashed with case-sensitive joaat (`::` written `__`, an optional `rage__`
prefix, first-letter case flips and snake_case->camelCase variants).

```
python3 rage_psc.py game.exe --names <data dirs/files...> [--name-list words.txt] \
    [--xml <xml dirs/files...>] --out out/
```

Outputs (keep them private; they describe the title):

- `schema.json`: every decoded struct with members.
- `members.csv`: one row per member.
- `overrides.csv`: values found in the given XML files, mapped onto
  (struct, member) by walking from root elements that name a struct
  (polymorphic `type=` attributes followed).
- `stats.json`: counts and naming coverage.

Limits: records whose member table is built by a dynamic initializer (in
`.bss` at load time) are listed as `unreadable`. Name hits are only as good as
the dictionary: a big dictionary also brings random joaat collisions (expect
roughly members x dictionary_size / 2^32 false names).

Requires Python 3.8+, no third-party modules.

Test: `python3 test_rage_psc.py`
