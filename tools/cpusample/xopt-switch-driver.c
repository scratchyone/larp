#include <stdio.h>
#include "sqlite3.h"

static int cb(void *u, int n, char **v, char **c) {
    (void)u; (void)c;
    for (int i = 0; i < n; i++) printf("%s%s", i ? "|" : "", v[i] ? v[i] : "NULL");
    printf("\n");
    return 0;
}

static const char *sql[] = {
    "CREATE TABLE t(id INTEGER PRIMARY KEY, a INT, b TEXT, c REAL)",
    "WITH RECURSIVE r(i, x) AS (SELECT 1, 12345 UNION ALL SELECT i+1, (x*1103515245+12345)%2147483648 FROM r WHERE i<20000) "
    "INSERT INTO t SELECT i, x%1000, printf('s%d_%x', x%977, x), (x%10007)/7.0 FROM r",
    "CREATE INDEX ta ON t(a)",
    "SELECT a%17, count(*), sum(a), round(avg(c),4), min(b), max(b) FROM t GROUP BY a%17 ORDER BY 1",
    "SELECT count(*), sum(length(b)) FROM t WHERE b LIKE 's1%_a%'",
    "SELECT group_concat(id, ',') FROM (SELECT id FROM t WHERE a BETWEEN 100 AND 103 ORDER BY id LIMIT 40)",
    "SELECT json_object('id', id, 'a', a, 'b', b, 'c', c) FROM t WHERE id % 1999 = 0",
    "SELECT upper(b), lower(upper(b)), substr(b, 2, 3), replace(b, '_', '-'), instr(b, 'a'), hex(b), trim('  ' || b || '  '), quote(c) FROM t WHERE id % 2503 = 1",
    "SELECT a, count(*) FROM t WHERE a < 20 GROUP BY a HAVING count(*) > 15 ORDER BY 2 DESC, 1",
    "WITH RECURSIVE g(n, v) AS (SELECT 0, 42 UNION ALL SELECT n+1, (v*6364136223846793005+1442695040888963407) & 0x7fffffffffffffff FROM g WHERE n < 50) SELECT n, v, v % 1000003, typeof(v) FROM g",
    "SELECT date('2024-02-28', '+' || (id%5) || ' days'), strftime('%Y-%j', '2023-12-31', '+' || id || ' hours') FROM t WHERE id <= 6",
    "SELECT sum(CASE WHEN a%3=0 THEN 1 WHEN a%3=1 THEN 2 ELSE 3 END), total(c*c), max(length(printf('%.3e|%08.2f|%-5s|%5d', c, c, b, a))) FROM t",
    "SELECT * FROM t WHERE id IN (1, 77, 4096, 19999) ORDER BY id DESC",
    NULL,
};

int main(void) {
    sqlite3 *db;
    char *err = 0;
    if (sqlite3_open(":memory:", &db)) return 1;
    for (int i = 0; sql[i]; i++) {
        if (sqlite3_exec(db, sql[i], cb, 0, &err) != SQLITE_OK) {
            printf("error %d: %s\n", i, err);
            sqlite3_free(err);
        }
    }
    sqlite3_close(db);
    return 0;
}
