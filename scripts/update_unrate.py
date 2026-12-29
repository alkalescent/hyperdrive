from hyperdrive.DataSource import LaborStats

bls = LaborStats()
# The rates of the last five years are revised at the end of each year.
bls.save_unemployment_rate(timeframe="6y")
