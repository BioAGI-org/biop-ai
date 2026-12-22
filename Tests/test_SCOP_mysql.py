# This code is part of the biop-ai distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Round-trip Bio.SCOP and Bio.SCOP.Astral through a MySQL server.

Uses the [mysql] section of Tests/biosql.ini, as the BioSQL MySQL tests do,
and runs once for each MySQL driver that is installed.
"""

import importlib
import unittest

import support
from common_BioSQL import load_biosql_ini

from Bio import MissingExternalDependencyError
from Bio.SCOP import Astral
from Bio.SCOP import Scop

DBHOST, DBUSER, DBPASSWD, _ = load_biosql_ini("mysql")
if not DBUSER:
    raise MissingExternalDependencyError("MySQL disabled in biosql.ini")

TESTDB = "scop_test"
SCOP_DIR = str(support.DATA / "SCOP")


class ScopMySQLTests(unittest.TestCase):
    """Write SCOP and ASTRAL tables, then read them back through the database."""

    def round_trip(self, driver):
        try:
            db = importlib.import_module(driver)
        except ImportError:
            self.skipTest(f"{driver} is not installed")
        login = {"host": DBHOST, "user": DBUSER, "password": DBPASSWD}
        try:
            conn = db.connect(**login)
        except Exception as e:  # noqa: BLE001 - any driver's connection error
            self.skipTest(f"cannot connect to MySQL with {driver}: {e}")
        cur = conn.cursor()
        cur.execute("DROP DATABASE IF EXISTS " + TESTDB)
        cur.execute("CREATE DATABASE " + TESTDB)
        conn.close()
        conn = db.connect(database=TESTDB, **login)
        self.addCleanup(conn.close)

        from_files = Scop(dir_path=SCOP_DIR, version="test")
        astral = Astral(scop=from_files, dir_path=SCOP_DIR, version="test")
        from_files.write_hie_sql(conn)
        from_files.write_cla_sql(conn)
        from_files.write_des_sql(conn)
        astral.writeToSQL(conn)
        conn.commit()

        scop = Scop(db_handle=conn)
        domain = scop.getDomainBySid("d3sdha_")
        self.assertEqual(domain.sunid, 14984)
        self.assertEqual(str(domain), str(from_files.getDomainBySid("d3sdha_")))
        family = scop.getNodeBySunid(46463)
        self.assertEqual(family.description, "Globins")
        self.assertEqual([n.sunid for n in family.getChildren()], [46464])
        self.assertEqual(family.getParent().sunid, 46458)
        self.assertEqual(domain.getAscendent("cl").sunid, 46456)
        self.assertEqual(
            [n.sunid for n in scop.getNodeBySunid(46456).getDescendents("fa")],
            [46463],
        )
        self.assertEqual(len(family.getDescendents("px")), 14)

        astral = Astral(scop=scop, db_handle=conn)
        self.assertEqual(astral.getSeqBySid("d3sdha_"), "AAAAA")
        self.assertEqual(len(astral.domainsClusteredById(100)), 3)

    def test_MySQLdb(self):
        self.round_trip("MySQLdb")

    def test_pymysql(self):
        self.round_trip("pymysql")

    def test_mysql_connector(self):
        self.round_trip("mysql.connector")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
