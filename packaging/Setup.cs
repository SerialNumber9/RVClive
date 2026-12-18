using System;
using System.IO;
using System.IO.Compression;
using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;
using System.Threading;
using System.Threading.Tasks;
using System.Text;

[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyProduct("RVClive")]
class Setup {
    const string Version="0.1.0";
    const long Bytes=RUNTIME_LENGTH;
    const string Digest="RUNTIME_DIGEST";
    static string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"RVClive");
    static bool quiet;
    static Form form;
    static Label message;
    static ProgressBar progress;
    static void Step(string text,int value) {
        if (quiet) return;
        form.Invoke((Action)(()=> { message.Text=text; progress.Value=value; }));
    }
    static void Resource(string name,string file) {
        using(var input=Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
        using(var dest=File.Create(file)) input.CopyTo(dest);
    }
    static void Check(string dir,string temp) {
        Resource("verify",Path.Combine(temp,"verify.py"));
        var info=new ProcessStartInfo(Path.Combine(dir,"python.exe"),"-I -B verify.py") {
            WorkingDirectory=temp,UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardError=true,StandardErrorEncoding=Encoding.UTF8 };
        info.EnvironmentVariables.Remove("PYTHONPATH");
        info.EnvironmentVariables.Remove("PYTHONHOME");
        var err=new StringBuilder();
        using(var p=Process.Start(info)){
            p.ErrorDataReceived+=(o,e)=> { if(e.Data!=null)err.AppendLine(e.Data); };
            p.BeginErrorReadLine();
            if (!p.WaitForExit(240000)) {p.Kill();throw new TimeoutException("运行环境自检超时");}
            p.WaitForExit();
            if(p.ExitCode!=0 || !File.Exists(Path.Combine(dir,"verified.txt")))
                throw new Exception("运行环境自检失败 "+err.ToString());
        }
    }
    static void Install(){
        Directory.CreateDirectory(root);
        if(Process.GetProcessesByName("RVClive").Length!=0) throw new Exception("请关闭 RVClive 后再安装。");
        string temp=Path.Combine(root,"install-"+Guid.NewGuid().ToString("N"));
        string stage=Path.Combine(temp,"runtime"), target=Path.Combine(root,"runtime"), backup=Path.Combine(temp,"previous");
        if(Directory.Exists(target) && (!File.Exists(Path.Combine(target,"verified.txt")) || (File.GetAttributes(target)&FileAttributes.ReparsePoint)!=0))
            throw new Exception("无法确认旧运行环境归属，请检查 "+target);
        Directory.CreateDirectory(stage);
        bool moved=false,done=false;
        try {
            string archive=Path.Combine(temp,"runtime.zip");
            using(var src=File.OpenRead(Assembly.GetExecutingAssembly().Location))
            using(var dest=File.Create(archive))
            using(var hash=SHA256.Create()){
                src.Seek(-Bytes,SeekOrigin.End);
                byte[] buf=new byte[1024*1024];
                long total=0; int n;
                while((n=src.Read(buf,0,buf.Length))!=0){
                    dest.Write(buf,0,n);
                    hash.TransformBlock(buf,0,n,null,0);
                    total+=n;
                    if(total%(32L*1024*1024)==0)Step("正在校验离线安装包…",(int)(total*20/Bytes));
                }
                hash.TransformFinalBlock(buf,0,0);
                if(BitConverter.ToString(hash.Hash).Replace("-","")!=Digest)throw new Exception("安装包校验失败");
            }
            Step("正在解压 Python 和 CUDA 运行库…",20);
            using(var zip=ZipFile.OpenRead(archive)){
                long total=0; int last=0;
                foreach(var e in zip.Entries){
                    string file=Path.GetFullPath(Path.Combine(stage,e.FullName));
                    if(!file.StartsWith(stage+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException();
                    Directory.CreateDirectory(Path.GetDirectoryName(file));
                    e.ExtractToFile(file);
                    total+=e.CompressedLength;
                    int pct=(int)(total*60/Bytes);
                    if(pct!=last){Step("正在解压推理环境…",20+pct);last=pct;}
                }
            }
            File.Delete(archive);
            Step("正在验证 ContentVec、FCPE 和推理依赖…",82);
            Check(stage,temp);
            Step("正在安装 RVClive…",94);
            string core=Path.Combine(temp,"application.exe");
            Resource("application",core);
            if(Directory.Exists(target)) Directory.Move(target,backup);
            Directory.Move(stage,target);
            moved=true;
            using(var app=Process.Start(new ProcessStartInfo(core,"/S"){UseShellExecute=false})){
                app.WaitForExit();
                if(app.ExitCode!=0)throw new Exception("应用安装失败 "+app.ExitCode);
            }
            done=true;
            Step("安装完成",100);
        } finally {
            if(!done){
                if(moved) Directory.Move(target,stage);
                if(Directory.Exists(backup))Directory.Move(backup,target);
            }
            Directory.Delete(temp,true);
        }
    }
    static int Run(){
        try{Install();return 0;}
        catch(Exception e){
            Directory.CreateDirectory(root);
            File.WriteAllText(Path.Combine(root,"install-error.log"),e.ToString());
            if(!quiet)MessageBox.Show(e.Message,"RVClive 安装失败");
            return 1;
        }
    }
    [STAThread] static int Main(string[] args){
        quiet=Array.Exists(args,s=>s.Equals("/S",StringComparison.OrdinalIgnoreCase));
        bool first;
        using(var mutex=new Mutex(true,"Local\\RVCliveInstaller",out first)){
            if(!first)return 2;
            if(quiet)return Run();
            Application.EnableVisualStyles();
            if(MessageBox.Show("将为当前用户安装 RVClive "+Version+"、Python、CUDA 推理库和基础模型。请预留 12 GB 磁盘空间。继续安装？","RVClive 离线安装",MessageBoxButtons.OKCancel)!=DialogResult.OK)return 2;
            form=new Form{Text="RVClive "+Version+" 安装",Width=500,Height=152,ControlBox=false,StartPosition=FormStartPosition.CenterScreen,FormBorderStyle=FormBorderStyle.FixedDialog};
            message=new Label{Left=24,Top=24,Width=430,Text="正在准备…"};
            progress=new ProgressBar{Top=60,Left=24,Width=430};
            form.Controls.Add(message); form.Controls.Add(progress);
            int code=1;
            form.Shown+=async (o,e)=>{code=await Task.Run((Func<int>)Run);form.Close();};
            Application.Run(form);
            if(code==0)MessageBox.Show("安装和运行环境验证已完成。可从开始菜单启动 RVClive。","RVClive");
            return code;
        }
    }
}
