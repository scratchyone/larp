# Testing larp-xopt switch tables

Same toolchain as `xopt-test.md`; the driver is an exe (sqlite 3.46.1 amalgamation, download it yourself).

    clang --driver-mode=cl --target=x86_64-pc-windows-msvc /O2 /MT <xwin -imsvc includes> -I<sqlite> \
      xopt-switch-driver.c <sqlite>/sqlite3.c -fuse-ld=lld /Fesq.exe /link <xwin /libpath libs>
    wine sq.exe > orig.txt
    xopt scan sq.exe --switches | grep '  switch' > switches.txt      # every recovered table
    xopt layout sq.exe --order reverse --out sq_rev.exe && wine sq_rev.exe | cmp - orig.txt
    # The moved code really uses its fresh tables: wreck every original table and it still runs.
    python3 xopt-switch-poison.py sq_rev.exe sq_rev_poison.exe switches.txt && wine sq_rev_poison.exe | cmp - orig.txt
    # Negative tests: one new table entry +1, one bound +1; the validator must reject both.
    xopt scan sq_rev.exe --switches | grep '  switch' > switches_rev.txt
    python3 xopt-switch-neg.py sq_rev.exe switches_rev.txt neg_entry.exe neg_bound.exe
    xopt validate sq.exe neg_entry.exe; xopt validate sq.exe neg_bound.exe   # both exit 1

Unit tests on a synthetic image (LLVM relative table, MSVC RVA table behind a byte index table,
shared table, missing bound, corrupted entry and bound): `cargo test -p larp-xopt --test switch`.
