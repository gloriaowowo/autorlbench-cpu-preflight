import glob, csv, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
out = csv.writer(open(sys.argv[2], "w"))
out.writerow(["tag", "step", "value"])
for d in glob.glob(sys.argv[1] + "/**/events.out.tfevents.*", recursive=True):
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    for tag in ea.Tags()["scalars"]:
        for e in ea.Scalars(tag):
            out.writerow([tag, e.step, e.value])
