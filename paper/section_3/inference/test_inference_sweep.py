"""Lightweight regressions for the sweep workflow. Run with python -m unittest."""

import ast
import gzip
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from infer_models import DEFAULTS, EXTRA, MODELS, TIMES, exposure_times, infer_folder, initialize, load_infer, rename_records
from plot_maps import collect
from prepare_counts import HERE, POINTS, GRID, AXES, counts_at, extract_condition, json_file, sha
from submit_inference import chunk_width, completed, main, submit


class SweepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_status_without_scientific_packages(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        json_file(inputs/"catalog.json", {"schema": 1, "points": []})
        result = subprocess.run([sys.executable, "-E", "-S", str(HERE/"submit_inference.py"),
                                 "status", "--work", str(self.tmp)], check=True, capture_output=True, text=True)
        self.assertIn("Counts ready", result.stdout)

    def test_kill_at_boundary_and_truncated_pool(self):
        base = "condition_0001/"
        row = dict(kills_data_path=base+"kills_data.csv", exposure=100, n_observations=3, n_simulations=2, total_kills=3)
        data = {row["kills_data_path"]: b"simulation,killer_id,seed,kills,exposure\n1,0,10,2,100\n1,1,10,0,100\n2,0,20,1,100\n",
                base+"runs_summary.csv": b"simulation,n_killers,n_targets,seed,duration,targets_killed,run_path\n1,2,8,10,100,2,runs/run_0001\n2,2,8,20,100,2,runs/run_0002\n"}
        first = base+"runs/run_0001/events.csv.gz"
        second = base+"runs/run_0002/events.csv.gz"
        header = b"event,time,killer_id,target_id\n"
        data[first] = gzip.compress(header + b"target_killed,25,0,1\ntarget_died,25,0,1\ntarget_killed,100,0,2\n")
        # Killer 1 in replicate 2 exists in the assay but was not in the saved pooled sample.
        data[second] = gzip.compress(header + b"target_killed,25.0001,0,1\ntarget_killed,50,1,2\n")
        dest = self.tmp/"counts.npz"
        extract_condition(data.__getitem__,row,dest)
        with np.load(dest) as z:
            for t, expected in ((24,[0,0,0]), (25,[1,0,0]), (50,[1,0,1]), (100,[2,0,1])):
                self.assertEqual(counts_at(z,t).tolist(), expected)
            with self.assertRaises(ValueError):
                counts_at(z,101)
        data[first] = gzip.compress(header + b"target_killed,25,1,1\ntarget_killed,100,0,2\n")
        with self.assertRaisesRegex(ValueError, "final kill counts"):
            extract_condition(data.__getitem__,row,dest)

    def test_reference_notebook_settings(self):
        cells = json.loads((HERE/"synthetic_data_inference.ipynb").read_text())["cells"]
        source = next("".join(c["source"]) for c in cells if "MODEL_ORDER =" in "".join(c["source"]))
        assignments = {n.targets[0].id:n.value for n in ast.parse(source).body if isinstance(n,ast.Assign)
                       and isinstance(n.targets[0],ast.Name)}
        self.assertEqual(list(MODELS),ast.literal_eval(assignments["MODEL_ORDER"]))
        kwargs = assignments["sampling"].keywords
        self.assertEqual(ast.unparse(next(k.value for k in kwargs if k.arg is None)),
                         "json.loads((SECTION / 'inference' / 'sampler_settings.json').read_text())")
        settings = {k.arg:ast.literal_eval(k.value) for k in kwargs if k.arg}
        self.assertIsNone(settings.pop("random_seed"))
        settings["lambda_prior_bounds"] = list(settings["lambda_prior_bounds"])
        self.assertEqual(DEFAULTS, {**json.loads((HERE/"sampler_settings.json").read_text()), **settings})
        # Read the two per-model settings from the same loop as the notebook.
        extras = {model:{} for model in MODELS}
        for node in ast.walk(ast.parse(source)):
            if isinstance(node,ast.If) and isinstance(node.test,ast.Compare) and isinstance(node.test.ops[0],ast.In):
                assign = node.body[0]
                for model in ast.literal_eval(node.test.comparators[0]):
                    extras[model][ast.literal_eval(assign.targets[0].slice)] = ast.literal_eval(assign.value)
        self.assertEqual(json.loads(json.dumps(extras)),EXTRA)
        self.assertEqual(exposure_times([100,25,50]),list(TIMES))
        for ts in ([0],[float("nan")],[25,25]):
            with self.assertRaises(ValueError):
                exposure_times(ts)

    def test_plan_evidence_and_missing_tile(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        pts = [dict(point=i,alpha=i,sigma_mu=.1,sigma_r=5,n=2,duration=100) for i in (1,2,3)]
        json_file(inputs/"catalog.json",dict(schema=1,grid={},points=pts))
        out = self.tmp/"analysis"
        plan = initialize(inputs,out,[25],draws=8,chains=2,cores=1,seed=99)
        self.assertEqual(initialize(inputs,out,[25],draws=8,chains=2,cores=1,seed=99),plan)
        with self.assertRaisesRegex(ValueError,"changed"):
            initialize(inputs,out,[50],draws=8,chains=2,cores=1,seed=99)
        signature = sha((out/"plan.json").read_bytes())
        for point, scores in [(1,[-4.,-2.,-2.+np.log(2.),-9.]),(2,[-3.,-3.,-4.,-6.])]:
            for model,score in zip(MODELS,scores):
                dest = infer_folder(out,point,25)/model
                dest.mkdir(parents=True)
                for n in ["posterior.nc","summary.csv"]:
                    (dest/n).touch()
                json_file(dest/"infer.json",dict(plan_sha256=signature,point=point,time=25,model=model,n=2,kills=2,
                          zero_killers=0,logml=score,chain_logml=[score,score],seed=1,seconds=1.))
        with self.assertRaisesRegex(ValueError,"unfinished"):
            collect(out)
        _,w,e=collect(out,partial=True)
        self.assertEqual(w.winner.tolist(),["Dis2P","tie"])
        self.assertEqual(len(e),8)
        self.assertTrue(w.bf_below_3.all())
        self.assertAlmostEqual(w.log10_bf_vs_runner_up.iloc[0],np.log10(2.))
        with self.assertRaisesRegex(ValueError,"Mismatched"):
            load_infer(dest, "different", point, 25, model)

    def test_renames_completed_legacy_records_without_changing_evidence_or_plan(self):
        output = self.tmp
        plan = dict(points=[dict(point=1,alpha=1,sigma_mu=.1,sigma_r=0,n=1)],times=[25])
        json_file(output/"plan.json",plan)
        sig = sha((output/"plan.json").read_bytes())
        for m in MODELS:
            dest = infer_folder(output,1,25)/m
            dest.mkdir(parents=True)
            json_file(dest/"fit.json",dict(plan_sha256=sig,point=1,time=25,model=m,n=1,kills=0,
                      zero_killers=1,logml=-1.,chain_logml=[-1.],seed=2,seconds=.1))
            for name in ("summary.csv","posterior.nc"):
                (dest/name).write_bytes(b"unchanged")
        (output/"p0001"/".fit.lock").touch()
        (output/"maps").mkdir()
        json_file(output/"maps/finished.json",dict(comparisons=1,fits=4,times=[25],partial=False))
        self.assertEqual(len(completed(output,plan)),4)
        before = collect(output)[2]
        (dest/"infer.json").write_bytes((dest/"fit.json").read_bytes())
        with self.assertRaises(FileExistsError):
            rename_records(output)
        self.assertEqual(len(list(output.rglob("fit.json"))),4)
        (dest/"infer.json").unlink()
        rename_records(output)
        rename_records(output)
        self.assertFalse(list(output.rglob("fit.json")))
        self.assertTrue((output/"p0001"/".infer.lock").is_file())
        self.assertEqual(json.loads((output/"maps/finished.json").read_text())["inferences"],4)
        self.assertEqual(sha((output/"plan.json").read_bytes()),sig)
        self.assertTrue(before.equals(collect(output)[2]))
        self.assertEqual(len(completed(output,plan)),4)

    def test_named_pilot_uses_config_and_reuses_inputs(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        json_file(inputs/"catalog.json",dict(schema=1,grid={},points=[dict(point=454,duration=100)]))
        with mock.patch.dict(DEFAULTS, draws=1234, chains=3, cores=2, threshold=.65, correlation_threshold=.025), \
             mock.patch("submit_inference.submit") as send, \
             mock.patch("sys.argv",["submit_inference.py","pilot","--name","tuned","--work",str(self.tmp)]):
            main()
        new = self.tmp/"analysis_25_50_100_tuned"
        plan = json.loads((new/"plan.json").read_text())
        self.assertEqual((plan["inputs"],send.call_args.args[3]),(str(inputs.resolve()),2))
        self.assertEqual([plan["sampling"][k] for k in ("draws","chains","cores","threshold","correlation_threshold")],
                         [1234,3,2,.65,.025])
        self.assertFalse((self.tmp/"analysis_25_50_100").exists())

    def test_bsub_receipt_and_retry(self):
        qsub = subprocess.CompletedProcess([],0,stdout="123.pbs-7\n")
        args = ["infer","--output","/tmp/out","--points",1]
        def launch(retry):
            submit(self.tmp,"pilot",args,6,16,"08:00:00",retry)
        with mock.patch.object(Path,"is_file",return_value=True), mock.patch("submit_inference.subprocess.run") as run:
            run.return_value=qsub
            launch(False)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[2:10],["-n",cmd[3],"-p","6","-m","16","-t","08:00:00"])
            self.assertIn("INFERENCE_CPUS=6",cmd)
            launch(False)
            self.assertEqual(run.call_count,1)
            def pbs(state):
                return subprocess.CompletedProcess([],0,stdout=json.dumps({"Jobs":{"123.pbs-7":{"Job_Name":cmd[3],"job_state":state}}}))
            run.side_effect=[pbs("R"),pbs("F"),qsub]
            launch(True)
            launch(True)
            self.assertEqual(run.call_count,4)
            run.side_effect=None
            run.return_value=subprocess.CompletedProcess([],0,stdout="qsub rejected submission\n")
            with self.assertRaisesRegex(ValueError,"No confirmed job ID"):
                submit(self.tmp,"b001",args,6,16,"08:00:00",False)
            with self.assertRaisesRegex(ValueError,"Unconfirmed submission"):
                submit(self.tmp,"b001",args,6,16,"08:00:00",True)
        self.assertEqual([chunk_width(s,8*3600) for s in [20,3600,18000]],[10,3,1])

    def test_full_grid_submits_every_nonpilot_point_once(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        pts = [dict(point=i,n=1000,duration=100,**dict(zip(AXES,triple))) for i,triple in enumerate(POINTS,1)]
        json_file(inputs/"catalog.json",dict(schema=1,grid=GRID,points=pts))
        def stage(s):
            with mock.patch("sys.argv",["submit_inference.py",s,"--work",str(self.tmp)]), redirect_stdout(io.StringIO()):
                main()
        with mock.patch("submit_inference.submit") as send:
            stage("pilot")
            output,tag,args,cores,mem,wall,retry = send.call_args.args
            self.assertEqual((tag,args[-1],cores,mem,wall),("pilot",454,6,16,"08:00:00"))
            signature=sha((output/"plan.json").read_bytes())
            for t in TIMES:
                for model in MODELS:
                    dest=infer_folder(output,454,t)/model
                    dest.mkdir(parents=True)
                    for n in ("posterior.nc","summary.csv"):
                        (dest/n).touch()
                    json_file(dest/"infer.json",dict(point=454,time=t,model=model,plan_sha256=signature,logml=-1.,seconds=1.))
            send.reset_mock()
            stage("full")
            assigned=[pid for call in send.call_args_list for pid in call.args[2][4:]]
            self.assertEqual(sorted(assigned),[pid for pid in range(1,1001) if pid!=454])
            self.assertEqual(len(send.call_args_list),100)

    def test_direct_full_covers_every_point_once_and_reuses_receipts(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        ids = list(range(1,len(POINTS)+1))
        json_file(inputs/"catalog.json",dict(schema=1,grid=GRID,points=[dict(point=i,duration=100) for i in ids]))
        wrapper = self.tmp/"bin/bsub"
        wrapper.parent.mkdir()
        wrapper.touch()
        def stage(*args):
            with mock.patch("sys.argv",["submit_inference.py",*args,"--work",str(self.tmp),"--name","smc500k"]), \
                 redirect_stdout(io.StringIO()) as out:
                main()
            return out.getvalue()
        with mock.patch.object(Path,"home",return_value=self.tmp), mock.patch("submit_inference.subprocess.run") as run:
            run.side_effect = (subprocess.CompletedProcess([],0,stdout=f"{i}.pbs-7\n") for i in ids)
            args = ("full","--skip-pilot","--walltime","72:00:00","--memory","32")
            stage(*args,"--through-batch","1")
            self.assertEqual(run.call_count,1)
            stage(*args,"--through-batch","1")
            self.assertEqual(run.call_count,1)
            stage(*args,"--through-batch","5")
            self.assertEqual(run.call_count,5)
            stage(*args)
            commands = [c.args[0] for c in run.call_args_list]
            self.assertEqual([c[c.index("--points")+1:] for c in commands],[[str(i)] for i in ids])
            self.assertTrue(all(c[1]==str(wrapper) and c[4:10]==["-p",str(DEFAULTS["cores"]),"-m","32","-t","72:00:00"]
                                for c in commands))
            output = self.tmp/"analysis_25_50_100_smc500k"
            plan = json.loads((output/"plan.json").read_text())
            self.assertEqual((plan["inputs"],plan["sampling"]),(str(inputs.resolve()),DEFAULTS))
            self.assertFalse((self.tmp/"analysis_25_50_100").exists())
            self.assertIn("0/12,000 inferences",stage("status"))
            stage("full","--skip-pilot")
            stage("full")
            stage("pilot")
            self.assertEqual(run.call_count,1000)

    def test_direct_full_wont_overlap_a_submitted_pilot(self):
        inputs = self.tmp/"inputs"
        inputs.mkdir()
        json_file(inputs/"catalog.json",dict(schema=1,grid={},points=[dict(point=454,duration=100)]))
        out = self.tmp/"analysis_25_50_100"
        initialize(inputs,out,TIMES)
        (out/"submitted.tsv").write_text("pilot\t123.pbs-7\n")
        with mock.patch("sys.argv",["submit_inference.py","full","--skip-pilot","--work",str(self.tmp)]), \
             mock.patch("submit_inference.submit") as send, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                main()
            self.assertIn("pilot was already submitted",err.getvalue())
            self.assertFalse((out/"batches.json").exists())
            send.assert_not_called()


if __name__=="__main__":
    unittest.main()
