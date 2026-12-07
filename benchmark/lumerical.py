# benchmark/lumerical.py
"""Lumerical helpers for the FDTD verification. Every setting matches run_sweep.py, so a simulated design
is directly comparable with the dataset spectra.

fd.run() saves into the open project, so the sweep project is copied and only the copy is opened.
"""
import shutil

from common import *

FSP = os.path.join(ROOT, B["fdtd"]["fsp_file"])
OBJECTS = ["FDTD", "Left ellipse", "Right ellipse"]
SOURCES = ["source", "Plane Source"]
MONITORS = ["R", "Reflection Monitor"]


def import_lumapi():
    try:
        import lumapi
        return lumapi
    except ImportError:
        for p in [r"C:\Program Files\Lumerical\v241\api\python", r"C:\Program Files\Lumerical\v232\api\python",
                  r"C:\Program Files\ANSYS Inc\v241\Lumerical\api\python", r"C:\Program Files\ANSYS Inc\v232\Lumerical\api\python"]:
            if os.path.exists(p):
                sys.path.append(p)
                try:
                    import lumapi
                    return lumapi
                except ImportError:
                    continue
    raise ImportError("lumapi not found. Check the Lumerical installation path in benchmark/lumerical.py")


def _first_existing(fd, names):
    for n in names:
        if int(fd.getnamednumber(n)) >= 1:
            return n
    return None


class FDTDRunner:
    def __init__(self):
        if not os.path.exists(FSP):
            fail(f"Lumerical project not found: {FSP} (config benchmark.fdtd.fsp_file)")
        lumapi = import_lumapi()
        os.makedirs(DIR_FDTD_WORK, exist_ok=True)
        self.work = os.path.join(DIR_FDTD_WORK, "verify_copy.fsp")
        shutil.copyfile(FSP, self.work)
        try:
            self.fd = lumapi.FDTD(filename=self.work, hide=True)
        except TypeError:
            self.fd = lumapi.FDTD(filename=self.work)
        fd = self.fd
        fd.switchtolayout()
        for n in OBJECTS:
            if int(fd.getnamednumber(n)) != 1:
                self.close()
                fail(f"object '{n}' not found exactly once in {os.path.basename(FSP)}")
        self.monitor = _first_existing(fd, MONITORS)
        src = _first_existing(fd, SOURCES)
        if self.monitor is None or src is None:
            self.close()
            fail(f"source {SOURCES} or reflection monitor {MONITORS} not found in the project")
        sim = CONFIG["simulation"]
        fd.setnamed(src, "wavelength start", sim["wavelength_start_nm"] * 1e-9)
        fd.setnamed(src, "wavelength stop", sim["wavelength_end_nm"] * 1e-9)
        fd.setnamed(self.monitor, "override global monitor settings", True)
        fd.setnamed(self.monitor, "frequency points", sim["wavelength_points"])
        say("OK", f"Lumerical ready: copy of {os.path.basename(FSP)}, source '{src}', monitor '{self.monitor}'")

    def simulate(self, g_um):
        """g_um = (H, Px, Py, R1, R2) in um. Returns (wavelength um, reflectance), same order as the dataset."""
        H, Px, Py, R1, R2 = [float(v) * 1e-6 for v in g_um]
        fd = self.fd
        fd.switchtolayout()
        fd.setnamed("FDTD", "x span", Px)
        fd.setnamed("FDTD", "y span", Py)
        for e in ("Left ellipse", "Right ellipse"):
            fd.setnamed(e, "radius", R1)
            fd.setnamed(e, "radius 2", R2)
            fd.setnamed(e, "z span", H)
        fd.run()
        res = fd.getresult(self.monitor, "T")
        return (np.asarray(res["lambda"]).flatten() * 1e6, np.real(np.asarray(res["T"])).flatten())

    def close(self):
        try:
            self.fd.close()
        except Exception:
            pass
