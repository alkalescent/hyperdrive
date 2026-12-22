import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import BitcoinData

counter = 0
bitcoin = BitcoinData()

try:
    filename = bitcoin.save_s2f_ratio(timeframe="max", retries=1 if C.TEST else 2)
    counter += 1
except Exception as e:
    print("Bitcoin S2F update failed.")
    print(e)
finally:
    filename = PathFinder().get_s2f_path()
    if C.CI and os.path.exists(filename):
        os.remove(filename)

try:
    filename = bitcoin.save_diff_ribbon(timeframe="max", retries=1 if C.TEST else 2)
    counter += 1
except Exception as e:
    print("Bitcoin Diff Ribbon update failed.")
    print(e)
finally:
    filename = PathFinder().get_diff_ribbon_path()
    if C.CI and os.path.exists(filename):
        os.remove(filename)

# SOPR has had no source since the vendor's browser login broke in August 2026,
# and block headers do not hold it. The stored rows stay as they are. Uncomment
# this and raise the floor below to 3 once a source exists.
# try:
#     filename = glass.save_sopr(timeframe="max", retries=1 if C.TEST else 2)
#     counter += 1
# except Exception as e:
#     print("Glassnode SOPR update failed.")
#     print(e)
# finally:
#     filename = PathFinder().get_sopr_path()
#     if C.CI and os.path.exists(filename):
#         os.remove(filename)

if counter < 2:
    exit(1)
