// MIT. Built with the Windows .NET Framework compiler. No external assemblies.
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;
using System.Web.Script.Serialization;

[assembly: AssemblyTitle("Racing AI Creator")]
[assembly: AssemblyVersion("0.1.0.1")]
[assembly: AssemblyInformationalVersion("0.1.0-beta.1")]

sealed class Package {
    public string name { get; set; }
    public string version { get; set; }
    public string url { get; set; }
    public string sha256 { get; set; }
    public long size { get; set; }
}

static class Launcher {
    const string Title = "Racing AI Creator   /   Beta 1";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Cache = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Racing AI Creator");
    static readonly Assembly Self = Assembly.GetExecutingAssembly();

    static string ReadResource(string name) {
        using (var stream = new StreamReader(Self.GetManifestResourceStream(name))) return stream.ReadToEnd();
    }

    static string Hash(string file) {
        using (var stream = File.OpenRead(file))
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    static void CheckFiles() {
        var items = new System.Collections.Generic.HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var line in ReadResource("inventory").Split(new[]{'\n'}, StringSplitOptions.RemoveEmptyEntries)) {
            var path = Path.GetFullPath(Path.Combine(Root, line.Substring(66).TrimEnd()));
            if (Hash(path) != line.Substring(0, 64)) throw new InvalidDataException("Modified file: " + path);
            items.Add(path);
        }
        foreach (string file in Directory.GetFiles(Path.Combine(Root, "app"), "*", SearchOption.AllDirectories))
            if (!items.Contains(file)) throw new InvalidDataException("Unexpected file: " + file);
    }

    static void Install(Package[] packages, string runtime) {
        Directory.CreateDirectory(Cache);
        string folder = Path.Combine(Cache, Guid.NewGuid().ToString("N"));
        string stage = Path.Combine(folder, "runtime");
        Directory.CreateDirectory(stage);
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        try {
            foreach (var pkg in packages) {
                string name = Path.GetFileName(new Uri(pkg.url).LocalPath);
                string temp = Path.Combine(folder, name);
                string local = Path.Combine(Root, "Offline", name);
                if (File.Exists(local)) {
                    Console.WriteLine("Verifying local " + name);
                    File.Copy(local, temp);
                } else {
                    Console.WriteLine("Downloading " + pkg.url);
                    using (var client = new WebClient()) client.DownloadFile(pkg.url, temp);
                }
                if (new FileInfo(temp).Length != pkg.size || Hash(temp) != pkg.sha256)
                    throw new InvalidDataException("Size or SHA-256 mismatch: " + name + ". No runtime installed.");
                Console.WriteLine("Verified " + name + ". Unpacking...");
                ZipFile.ExtractToDirectory(temp, pkg.name == "Python" ? stage : Path.Combine(stage, "Lib", "site-packages"));
            }
            if (!File.Exists(Path.Combine(stage, "python.exe")) ||
                !File.Exists(Path.Combine(stage, "Lib", "site-packages", "numpy", "__init__.py")))
                throw new InvalidDataException("Incomplete runtime.");
            Directory.Move(stage, runtime);
        } finally {
            // Only our newly allocated staging directory, never the source files or an installed runtime.
            if (Directory.Exists(folder)) Directory.Delete(folder, true);
        }
    }

    [STAThread]
    static int Main(string[] args) {
        bool check = args.Length == 1 && (args[0] == "--check" || args[0] == "--install-and-check");
        if (args.Length != 0 && !check) return 2;
        try {
            CheckFiles();
            string record = ReadResource("dependencies");
            var packages = new JavaScriptSerializer().Deserialize<Package[]>(record);
            string runtime = Path.Combine(Cache, packages[0].sha256.Substring(0,12) + "-" + packages[1].sha256.Substring(0,12));
            if (!Directory.Exists(runtime)) {
                if (check && args[0] == "--check") throw new IOException("Runtime not installed. Run Creator once.");
                if (!check && MessageBox.Show(
                    "Set up Python " + packages[0].version + " and NumPy " + packages[1].version + " for this user?\n\n" +
                    "Creator needs these packages to calculate profiles. It uses matching files from Offline or downloads " +
                    "up to 46.1 MB from python.org and files.pythonhosted.org. See README.txt and dependencies.json " +
                    "for terms and checksums. No track data is uploaded.\n\nInstall to " + runtime + "?",
                    Title, MessageBoxButtons.YesNo, MessageBoxIcon.Information) != DialogResult.Yes) return 0;
                Install(packages, runtime);
            }
            string script = Path.Combine(Root, "app", "start.py");
            var child = new ProcessStartInfo(Path.Combine(runtime, "python.exe"),
                "-I -B -X utf8 " + "\"" + script + "\"" + (check ? " --check" : ""));
            child.UseShellExecute = false;
            child.WorkingDirectory = check ? Environment.CurrentDirectory : runtime;
            child.EnvironmentVariables["OPENBLAS_NUM_THREADS"] = "1";
            foreach (var key in new[]{"TCL_LIBRARY","TK_LIBRARY","TCLLIBPATH","PYTHONPATH","PYTHONHOME"})
                child.EnvironmentVariables.Remove(key);
            child.EnvironmentVariables["PATH"] = Environment.SystemDirectory + ";" +
                Environment.GetFolderPath(Environment.SpecialFolder.Windows);
            child.CreateNoWindow = !check;
            if (!check) HideOwnConsole();
            using (var process = Process.Start(child)) {
                process.WaitForExit();
                if (process.ExitCode != 0) throw new Exception("Creator failed. Run --check from an empty folder for details.");
                return 0;
            }
        } catch (Exception error) {
            if (check) Console.Error.WriteLine(error.Message);
            else MessageBox.Show(error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    static extern uint GetConsoleProcessList([System.Runtime.InteropServices.Out] uint[] ids, uint length);
    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    static extern bool FreeConsole();
    static void HideOwnConsole() {
        if (GetConsoleProcessList(new uint[2], 2) == 1) FreeConsole();
    }
}
