using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

namespace ExamCleanerSetup
{
    /// <summary>限制长度的只读子流，用于直接读取 exe 尾部附加的 zip 载荷。</summary>
    internal sealed class SubStream : Stream
    {
        private readonly Stream _base;
        private readonly long _start;
        private readonly long _length;
        private long _pos;

        public SubStream(Stream baseStream, long start, long length)
        {
            _base = baseStream;
            _start = start;
            _length = length;
            _pos = 0;
        }

        public override bool CanRead { get { return true; } }
        public override bool CanSeek { get { return true; } }
        public override bool CanWrite { get { return false; } }
        public override long Length { get { return _length; } }

        public override long Position
        {
            get { return _pos; }
            set { _pos = value; }
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            long remain = _length - _pos;
            if (remain <= 0) return 0;
            if (count > remain) count = (int)remain;
            _base.Position = _start + _pos;
            int n = _base.Read(buffer, offset, count);
            _pos += n;
            return n;
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            if (origin == SeekOrigin.Begin) _pos = offset;
            else if (origin == SeekOrigin.Current) _pos += offset;
            else _pos = _length + offset;
            return _pos;
        }

        public override void Flush() { }
        public override void SetLength(long value) { throw new NotSupportedException(); }
        public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
    }

    /// <summary>安装进度窗口。解压约一分钟，必须有可见进度，否则用户以为卡死。</summary>
    internal sealed class ProgressForm : Form
    {
        private readonly Label _label;
        private readonly ProgressBar _bar;

        public ProgressForm()
        {
            Text = "试卷重练 安装程序";
            ClientSize = new Size(470, 128);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            StartPosition = FormStartPosition.CenterScreen;
            MaximizeBox = false;
            MinimizeBox = false;
            ShowInTaskbar = true;
            BackColor = Color.White;

            _label = new Label();
            _label.SetBounds(22, 22, 426, 24);
            _label.Text = "正在准备…";
            _label.Font = new Font("Microsoft YaHei", 9F);

            _bar = new ProgressBar();
            _bar.SetBounds(22, 56, 426, 20);
            _bar.Minimum = 0;
            _bar.Maximum = 1000;

            var tip = new Label();
            tip.SetBounds(22, 86, 426, 22);
            tip.Text = "全程本地安装，不联网。占用约 1 GB。";
            tip.ForeColor = Color.Gray;
            tip.Font = new Font("Microsoft YaHei", 8F);

            Controls.Add(_label);
            Controls.Add(_bar);
            Controls.Add(tip);
            Show();
            Application.DoEvents();
        }

        public void Set(string text, double pct)
        {
            _label.Text = text;
            int v = (int)Math.Round(Math.Max(0, Math.Min(100, pct)) * 10.0);
            if (v >= _bar.Minimum && v <= _bar.Maximum) _bar.Value = v;
            Application.DoEvents();
        }
    }

    /// <summary>安装位置选择窗口。安装前把实际路径摆出来，也让用户能换到空间更大的盘。</summary>
    internal sealed class PathForm : Form
    {
        private readonly TextBox _box;
        private readonly Label _hint;
        private readonly string _default;
        private int _shownTick;

        public string SelectedPath;

        public PathForm(string defaultPath)
        {
            _default = defaultPath;
            SelectedPath = null;

            Text = "试卷重练 安装程序 · 选择安装位置";
            ClientSize = new Size(548, 200);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            StartPosition = FormStartPosition.CenterScreen;
            MaximizeBox = false;
            MinimizeBox = false;
            ShowInTaskbar = true;
            BackColor = Color.White;
            Font = new Font("Microsoft YaHei", 9F);

            var title = new Label();
            title.SetBounds(20, 16, 508, 22);
            title.Text = "程序将安装到下面的文件夹（占用约 1 GB）：";
            title.Font = new Font("Microsoft YaHei", 9.5F);

            _box = new TextBox();
            _box.SetBounds(20, 44, 396, 26);
            _box.Text = defaultPath;
            _box.TextChanged += delegate { UpdateHint(); };

            var browse = new Button();
            browse.SetBounds(424, 43, 104, 28);
            browse.Text = "浏览…";
            browse.Click += BrowseClick;

            _hint = new Label();
            _hint.SetBounds(20, 78, 508, 70);
            _hint.ForeColor = Color.Gray;
            _hint.Font = new Font("Microsoft YaHei", 8F);

            var reset = new Button();
            reset.SetBounds(20, 156, 104, 30);
            reset.Text = "恢复默认";
            reset.Click += delegate { _box.Text = _default; UpdateHint(); };

            var ok = new Button();
            ok.SetBounds(310, 156, 104, 30);
            ok.Text = "开始安装";
            ok.Click += OkClick;

            var cancel = new Button();
            cancel.SetBounds(424, 156, 104, 30);
            cancel.Text = "取消";
            cancel.DialogResult = DialogResult.Cancel;

            AcceptButton = ok;
            CancelButton = cancel;

            Controls.Add(title);
            Controls.Add(_box);
            Controls.Add(browse);
            Controls.Add(_hint);
            Controls.Add(reset);
            Controls.Add(ok);
            Controls.Add(cancel);

            // 上一个"是否安装"框如果被回车确认，那次按键会带到这里，
            // 让默认按钮瞬间生效、用户根本没看见这个窗口。显示后短暂忽略确认。
            Shown += delegate
            {
                _shownTick = Environment.TickCount;
                _box.Focus();
                _box.SelectionStart = _box.Text.Length;
            };
            UpdateHint();
        }

        public static string DefaultPath()
        {
            return Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "试卷重练");
        }

        /// <summary>下方灰字提示：磁盘剩余空间、是否需要管理员权限。</summary>
        private void UpdateHint()
        {
            string raw = _box.Text.Trim();
            string full = TryFullPath(raw);
            if (raw.Length == 0) { _hint.Text = "路径不能为空。"; return; }
            if (full == null) { _hint.Text = "路径含有非法字符，或写法不完整。"; return; }

            var sb = new System.Text.StringBuilder();
            sb.Append("默认位置在当前用户目录下，安装和使用都不需要管理员权限。");
            try
            {
                string drive = Path.GetPathRoot(full);
                var di = new DriveInfo(drive);
                sb.Append(string.Format("{0} 可用 {1:N1} GB。", drive, di.AvailableFreeSpace / 1073741824.0));
            }
            catch { }
            if (IsSystemDir(full))
                sb.Append("注意：这个位置在系统目录下，普通身份运行会因权限不足解压失败。");
            _hint.Text = sb.ToString();
        }

        private static string TryFullPath(string raw)
        {
            if (raw.Length == 0) return null;
            try
            {
                string s = raw.Trim('"').Trim();
                if (s.Length == 0) return null;
                // 必须是完整路径：否则相对路径会落到安装包所在目录，用户不知道装到哪去了
                if (!Path.IsPathRooted(s)) return null;
                if (s.IndexOfAny(Path.GetInvalidPathChars()) >= 0) return null;
                string full = Path.GetFullPath(s);
                // 只允许盘符后面那一个冒号，D:\a:b\c 这类写法交给系统会失败
                string rest = full.Substring(Path.GetPathRoot(full).Length);
                if (rest.IndexOf(':') >= 0) return null;
                return full;
            }
            catch { return null; }
        }

        private static bool IsSystemDir(string full)
        {
            string[] roots = new string[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                Environment.GetFolderPath(Environment.SpecialFolder.Windows),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData)
            };
            foreach (string r in roots)
            {
                if (string.IsNullOrEmpty(r)) continue;
                if (full.StartsWith(r.TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(full.TrimEnd('\\'), r.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }

        /// <summary>实测能否在该目录（或其最近的已存在上级）写入，比只看路径猜权限可靠。</summary>
        private static bool CanWriteDir(string dir)
        {
            string probe = dir;
            int guard = 0;
            while (!string.IsNullOrEmpty(probe) && !Directory.Exists(probe) && guard++ < 32)
            {
                DirectoryInfo p = Directory.GetParent(probe);
                if (p == null) return false;
                probe = p.FullName;
            }
            if (!Directory.Exists(probe)) return false;
            string tmp = Path.Combine(probe, ".exam_write_" + Guid.NewGuid().ToString("N").Substring(0, 8));
            try
            {
                using (var fs = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write)) { }
                File.Delete(tmp);
                return true;
            }
            catch { return false; }
        }

        private void BrowseClick(object sender, EventArgs e)
        {
            using (var dlg = new FolderBrowserDialog())
            {
                dlg.Description = "选择安装位置，建议在其中新建一个「试卷重练」文件夹";
                dlg.ShowNewFolderButton = true;
                try
                {
                    string cur = TryFullPath(_box.Text.Trim());
                    if (cur != null && Directory.Exists(cur)) dlg.SelectedPath = cur;
                    else if (cur != null) dlg.SelectedPath = Path.GetDirectoryName(cur);
                }
                catch { }
                if (dlg.ShowDialog(this) == DialogResult.OK) _box.Text = dlg.SelectedPath;
            }
        }

        private void OkClick(object sender, EventArgs e)
        {
            if (Environment.TickCount - _shownTick < 700) return;

            string full = TryFullPath(_box.Text.Trim());
            if (full == null)
            {
                MessageBox.Show(this,
                    "安装位置要填完整路径，例如 D:\\试卷重练。\n" +
                    "也不能包含 : * ? \" < > | 这些字符。",
                    "试卷重练 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string root = Path.GetPathRoot(full);
            if (string.Equals(full.TrimEnd('\\'), root.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
            {
                MessageBox.Show(this, "请不要直接装在磁盘根目录下，\n请在盘里选一个文件夹，例如 " + root + "试卷重练。",
                    "试卷重练 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (full.Length > 120)
            {
                MessageBox.Show(this, "安装路径太长（超过 120 个字符），部分工具会打不开，请换一个短一些的目录。",
                    "试卷重练 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (!CanWriteDir(full))
            {
                MessageBox.Show(this,
                    "这个位置现在写不进去：\n" + full +
                    "\n\n常见原因是 Program Files 这类系统目录需要管理员权限。\n请换一个位置，比如默认位置，或 D 盘上的文件夹。",
                    "试卷重练 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            SelectedPath = full;
            DialogResult = DialogResult.OK;
            Close();
        }
    }

    internal static class Program
    {
        private const string AppName = "试卷重练";
        private static bool Silent;
        private const string Version = "1.28";
        private const string Intro =
            "试卷重练 v" + Version + "\n\n" +
            "离线把写过的试卷还原成空白卷：自动转正、透视矫正、美化、擦除手写与批改痕迹，" +
            "输出图片或 A4 PDF。横着拍、拍倒了也能自动摆正。\n\n" +
            "本次更新：①安装时可以自己选安装位置，窗口里直接显示实际路径，也能换到空间更大的盘；" +
            "②选好路径会先试写一次，装到没有写权限的目录会当场提示，不会解压到一半才失败；" +
            "③选择窗口里显示目标盘的剩余空间；④界面上方提示旧版本残留，避免装出两份。\n\n" +
            "全程本机运行，不联网、不上传图片、无任何费用。\n\n" +
            "安装位置：下一步可选，默认 %LOCALAPPDATA%\\试卷重练\n占用空间：约 1 GB\n\n是否现在安装？";

        [STAThread]
        private static int Main(string[] args)
        {
            bool silent = args.Length > 0 && args[0] == "/S";
            Silent = silent;
            ProgressForm form = null;
            try
            {
                string exePath = Assembly.GetExecutingAssembly().Location;
                long totalLen = new FileInfo(exePath).Length;

                long payloadLen;
                using (var fs = new FileStream(exePath, FileMode.Open, FileAccess.Read))
                {
                    if (totalLen < 16) { Fail("安装文件不完整。"); return 2; }
                    fs.Seek(-8, SeekOrigin.End);
                    var buf = new byte[8];
                    fs.Read(buf, 0, 8);
                    payloadLen = BitConverter.ToInt64(buf, 0);
                }
                long payloadStart = totalLen - 8 - payloadLen;
                if (payloadStart <= 0 || payloadLen <= 0)
                {
                    Fail("安装文件已损坏，请重新下载。");
                    return 2;
                }

                string defaultTarget = PathForm.DefaultPath();
                string target = defaultTarget;

                if (!silent)
                {
                    var r = MessageBox.Show(Intro, AppName + " 安装程序",
                        MessageBoxButtons.YesNo, MessageBoxIcon.Question);
                    if (r != DialogResult.Yes) return 0;

                    string chosen;
                    using (var pf = new PathForm(defaultTarget))
                    {
                        if (pf.ShowDialog() != DialogResult.OK) return 0;
                        chosen = pf.SelectedPath;
                    }
                    if (string.IsNullOrEmpty(chosen)) return 0;
                    target = chosen;

                    // 换到别的位置时提醒旧安装还在，否则同一台机器会留下两份
                    if (!string.Equals(target, defaultTarget, StringComparison.OrdinalIgnoreCase)
                        && File.Exists(Path.Combine(defaultTarget, "版本.txt")))
                    {
                        var rOld = MessageBox.Show(
                            "默认位置已经装过一份「" + AppName + "」：\n" + defaultTarget +
                            "\n\n本次会安装到新位置，旧的那份不会自动删除。" +
                            "如果需要清理，请到旧位置运行「卸载" + AppName + "」。\n\n继续安装到新位置？",
                            AppName + " 安装程序", MessageBoxButtons.YesNo, MessageBoxIcon.Information);
                        if (rOld != DialogResult.Yes) return 0;
                    }

                    if (Directory.Exists(target) && File.Exists(Path.Combine(target, "版本.txt")))
                    {
                        var r2 = MessageBox.Show(
                            "检测到已安装的 " + AppName + "：\n" + target +
                            "\n\n继续将覆盖旧版本（任务记录会保留）。是否继续？",
                            AppName + " 安装程序", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
                        if (r2 != DialogResult.Yes) return 0;
                    }

                    // 程序正在运行时文件被占用，解压会失败，先让用户关掉
                    if (IsRunning(target))
                    {
                        MessageBox.Show(
                            "检测到「" + AppName + "」正在运行。\n\n请先关闭它的窗口，再点确定继续安装。",
                            AppName + " 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    }
                }

                Directory.CreateDirectory(target);

                if (!silent) { form = new ProgressForm(); }
                if (form != null) form.Set("正在解压程序文件…", 2);

                using (var fs = new FileStream(exePath, FileMode.Open, FileAccess.Read, FileShare.Read))
                using (var sub = new SubStream(fs, payloadStart, payloadLen))
                using (var zip = new ZipArchive(sub, ZipArchiveMode.Read))
                {
                    int done = 0;
                    int total = Math.Max(1, zip.Entries.Count);
                    var sw = Stopwatch.StartNew();
                    foreach (var entry in zip.Entries)
                    {
                        done++;
                        string dest = Path.Combine(target,
                            entry.FullName.Replace('/', Path.DirectorySeparatorChar));
                        if (entry.FullName.EndsWith("/"))
                        {
                            Directory.CreateDirectory(dest);
                            continue;
                        }
                        Directory.CreateDirectory(Path.GetDirectoryName(dest));
                        using (var src = entry.Open())
                        using (var dst = new FileStream(dest, FileMode.Create, FileAccess.Write, FileShare.None))
                        {
                            src.CopyTo(dst, 1 << 20);
                        }
                        if (form != null && (done % 40 == 0 || done == total))
                        {
                            form.Set(string.Format("正在解压程序文件…  {0}/{1}", done, total),
                                     2 + 86.0 * done / total);
                        }
                    }
                    sw.Stop();
                }

                if (form != null) form.Set("正在创建快捷方式…", 92);

                // 快捷方式直接指向 pythonw.exe + launcher.py：
                // 不经过 .bat，就没有黑色控制台窗口
                string pyw = Path.Combine(target, "runtime\\pythonw.exe");
                string launcher = Path.Combine(target, "launcher.py");
                string icon = Path.Combine(target, "app.ico");

                string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                CreateShortcut(Path.Combine(desktop, AppName + ".lnk"),
                    pyw, "\"" + launcher + "\"", target, icon, AppName + " · 本地离线程序");

                string programs = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.Programs), AppName);
                Directory.CreateDirectory(programs);
                CreateShortcut(Path.Combine(programs, AppName + ".lnk"),
                    pyw, "\"" + launcher + "\"", target, icon, AppName + " · 本地离线程序");
                CreateShortcut(Path.Combine(programs, "卸载" + AppName + ".lnk"),
                    Path.Combine(target, "卸载.bat"), "", target, icon, "卸载" + AppName);

                if (form != null) form.Set("正在登记卸载信息…", 96);
                WriteUninstallEntry(target, pyw);

                if (form != null) form.Set("安装完成，正在启动…", 100);
                System.Threading.Thread.Sleep(350);
                if (form != null) { form.Close(); form = null; }

                try
                {
                    var psi = new ProcessStartInfo(pyw, "\"" + launcher + "\"");
                    psi.WorkingDirectory = target;
                    psi.UseShellExecute = false;
                    Process.Start(psi);
                }
                catch { /* 启动失败不影响安装结果 */ }

                if (!silent)
                {
                    MessageBox.Show(
                        "安装完成。\n\n安装位置：" + target + "\n\n"
                        + "桌面和开始菜单都已创建「" + AppName + "」快捷方式，"
                        + "双击即可使用，不会再弹出黑色命令行窗口。\n\n"
                        + "关闭程序窗口后，后台服务会自动结束。",
                        AppName + " 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                return 0;
            }
            catch (Exception ex)
            {
                if (form != null) { try { form.Close(); } catch { } }
                Fail("安装失败：\n" + ex.Message);
                return 1;
            }
        }

        /// <summary>用 WScript.Shell 的 COM 接口建快捷方式（不需要额外引用）。</summary>
        private static void CreateShortcut(string lnkPath, string targetPath, string arguments,
                                           string workDir, string iconPath, string desc)
        {
            object shell = null;
            try
            {
                Type t = Type.GetTypeFromProgID("WScript.Shell");
                if (t == null) throw new InvalidOperationException("WScript.Shell 不可用");
                shell = Activator.CreateInstance(t);
                object lnk = t.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod,
                    null, shell, new object[] { lnkPath });
                Type lt = lnk.GetType();
                lt.InvokeMember("TargetPath", BindingFlags.SetProperty, null, lnk, new object[] { targetPath });
                lt.InvokeMember("Arguments", BindingFlags.SetProperty, null, lnk, new object[] { arguments });
                lt.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, lnk, new object[] { workDir });
                lt.InvokeMember("Description", BindingFlags.SetProperty, null, lnk, new object[] { desc });
                if (!string.IsNullOrEmpty(iconPath) && File.Exists(iconPath))
                {
                    lt.InvokeMember("IconLocation", BindingFlags.SetProperty, null, lnk,
                        new object[] { iconPath + ",0" });
                }
                lt.InvokeMember("Save", BindingFlags.InvokeMethod, null, lnk, new object[0]);
            }
            finally
            {
                if (shell != null && Marshal.IsComObject(shell)) Marshal.ReleaseComObject(shell);
            }
        }

        private static void WriteUninstallEntry(string target, string iconExe)
        {
            try
            {
                using (var k = Registry.CurrentUser.CreateSubKey(
                    @"Software\Microsoft\Windows\CurrentVersion\Uninstall\ExamCleaner"))
                {
                    if (k == null) return;
                    k.SetValue("DisplayName", AppName);
                    k.SetValue("DisplayVersion", Version);
                    k.SetValue("Publisher", "本地开源方案");
                    k.SetValue("InstallLocation", target);
                    k.SetValue("DisplayIcon", File.Exists(iconExe) ? iconExe : target);
                    k.SetValue("UninstallString", "\"" + Path.Combine(target, "卸载.bat") + "\"");
                    k.SetValue("NoModify", 1, RegistryValueKind.DWord);
                    k.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                    long sizeKb = 0;
                    try
                    {
                        foreach (var f in new DirectoryInfo(target).GetFiles(
                                     "*", SearchOption.AllDirectories))
                            sizeKb += f.Length / 1024;
                    }
                    catch { }
                    if (sizeKb > 0)
                        k.SetValue("EstimatedSize", (int)Math.Min(int.MaxValue, sizeKb),
                                   RegistryValueKind.DWord);
                }
            }
            catch { /* 注册表不可写不影响使用 */ }
        }

        /// <summary>目标目录下是否有正在运行的 python/pythonw 进程。</summary>
        private static bool IsRunning(string target)
        {
            try
            {
                string exeDir = Path.GetFullPath(target).TrimEnd('\\') + "\\";
                foreach (var p in Process.GetProcesses())
                {
                    try
                    {
                        string name = p.ProcessName.ToLowerInvariant();
                        if (name != "python" && name != "pythonw") continue;
                        string path = p.MainModule.FileName;
                        if (path != null && path.StartsWith(exeDir, StringComparison.OrdinalIgnoreCase))
                            return true;
                    }
                    catch { }
                }
            }
            catch { }
            return false;
        }

        private static void Fail(string msg)
        {
            // 静默安装（/S）下不能弹窗：没有人在旁边点确定，进程会一直挂着。
            // 改成写日志文件，由调用方读日志判断成败。
            if (Silent)
            {
                try
                {
                    File.WriteAllText(
                        Path.Combine(Path.GetTempPath(), "examcleaner_install_error.txt"),
                        DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "\r\n" + msg,
                        System.Text.Encoding.UTF8);
                }
                catch { }
                return;
            }
            MessageBox.Show(msg, AppName + " 安装程序", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}




























