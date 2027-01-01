import csv
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from compare import check_losses, order, validate
from gemm_profile import weighted


def sample(path):
  with path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens", "train_loss", "val_loss", "tok_per_s", "mfu"])
    for i in range(30):
      w.writerow([i, 32768*(i+1), 8, 8 if i%10==0 else "", 100 if i%2 else 200, .1])
  path.with_suffix(".log").write_text("".join(f"step {i}/30  val 8.0000\n" for i in range(0,31,10)))


def test_compare(tmp_path):
  assert order(0,"graphs") == order(1,"graphs")[::-1]
  p = tmp_path/"trial.csv"
  sample(p)
  result = validate(p)
  assert result["tokens_per_second"] == pytest.approx(25/(13/100+12/200))
  with pytest.raises(ValueError): check_losses(result, {"val":7.5})
  for bad in ("", "step 30/30  val nan\n"):
    p.with_suffix(".log").write_text(bad)
    with pytest.raises(ValueError): validate(p)
  sample(p)
  csv_data = p.read_text()
  for invalid in (csv_data[:-50], csv_data.replace("32768,", "32767,"), csv_data.replace(",100,", ",nan,")):
    p.write_text(invalid)
    with pytest.raises(ValueError): validate(p)


def test_weighted(tmp_path):
  path = tmp_path/"profile.csv"
  with path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kind","name","launches","seconds"])
    for m,n,k,num in [(16384,768,768,288),(16384,50304,768,2),(50304,768,16384,2),(16384,768,50304,2)]:
      w.writerow(["gemm bf16", f"B1 M{m} N{n} K{k} a:k-fast b:n-fast ops", num, num*1e-5])
  assert sum(r["ms_per_step"] for r in weighted(path,1)) == pytest.approx(2.94)
  with pytest.raises(ValueError): weighted(path,2)
