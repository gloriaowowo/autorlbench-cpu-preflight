import skrl, os
f = os.path.join(os.path.dirname(skrl.__file__), "agents", "torch", "trpo", "trpo.py")
s = open(f).read()
old = "        logstd_1\n        - logstd_2\n"
new = "        logstd_2\n        - logstd_1\n"
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
print("patched", f)
