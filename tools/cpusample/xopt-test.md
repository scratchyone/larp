# Testing larp-xopt without a game

Synthetic workload: sqlite 3.46.1 amalgamation (download it yourself) plus `xopt-test-dll.c`.

    clang --driver-mode=cl --target=x86_64-pc-windows-msvc /O2 /MT /LD <xwin -imsvc includes> -I<sqlite> \
      xopt-test-dll.c <sqlite>/sqlite3.c -fuse-ld=lld /Fe:sqt.dll /link <xwin /libpath libs>
    xopt scan sqt.dll                                  # what can move, and why the rest cannot
    xopt layout sqt.dll --order reverse --out r.dll   # file mode, proven before it is written
    xopt memtest sqt.dll                               # the load-time path, proven
    # In-memory, really executed (Windows or Wine): loads the DLL, moves every movable function in
    # reverse order, compares the SQL output and an SEH fault unwound through moved frames.
    LARP_XOPT_TEST_DLL='Z:\tmp\sqt.dll' wine larp_loader-<hash>.exe moved_dll --nocapture
