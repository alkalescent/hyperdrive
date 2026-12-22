import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import BitcoinData, Bitview

counter = 0
bitcoin = BitcoinData()
bitview = Bitview(bitcoin.client)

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

try:
    filename = bitview.save_sopr(timeframe="max", retries=1 if C.TEST else 2)
    counter += 1
except Exception as e:
    print("Bitview SOPR update failed.")
    print(e)
finally:
    filename = PathFinder().get_sopr_path()
    if C.CI and os.path.exists(filename):
        os.remove(filename)

if counter < 3:
    exit(1)
