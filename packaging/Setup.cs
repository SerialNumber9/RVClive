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
    static string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"RVClive");
    static bool quiet,repair;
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
    static void Python(string dir,string temp,string script,int seconds) {

        var info=new ProcessStartInfo(Path.Combine(dir,"python.exe"),"-I -B "+script) {
            WorkingDirectory=temp,UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardOutput=true,RedirectStandardError=true,StandardErrorEncoding=Encoding.UTF8 };
        info.EnvironmentVariables.Remove("PYTHONPATH");
        info.EnvironmentVariables.Remove("PYTHONHOME");
        var err=new StringBuilder();
        using(var p=Process.Start(info)){
            p.ErrorDataReceived+=(o,e)=> { if(e.Data!=null)err.AppendLine(e.Data); };
            long bytes=0, size=3300;
            string mode="CUDA";
            p.OutputDataReceived+=(o,e)=>{
                long count;
                if(e.Data=="CPU"){size=680;mode="CPU";}
                if(e.Data=="Install")Step("正在安装已校验的 Python 依赖…",77);
                if(long.TryParse(e.Data,out count)){
                    long before=bytes;
                    bytes+=count;
                    if(bytes/4194304!=before/4194304)
                        Step("正在下载 "+mode+" 环境和基础模型，已接收 "+bytes/1048576+" MiB",10+(int)Math.Min(65,bytes/1048576*65/size));
                }
            };
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            if (!p.WaitForExit(seconds*1000)) {p.Kill();throw new TimeoutException("运行环境安装或自检超时");}
            p.WaitForExit();
            if(p.ExitCode!=0)
                throw new Exception("运行环境安装或自检失败 "+err.ToString());
        }
    }
    static void Bootstrap(string stage,string temp){
        string zip=Path.Combine(temp,"python.zip");
        System.Net.ServicePointManager.SecurityProtocol=System.Net.SecurityProtocolType.Tls12;
        for(int i=1;i<=3;i++){
            Step("正在下载并校验 Python 3.12.10（第 "+i+" 次）…",5);
            try{
                using(var client=new System.Net.WebClient())
                    client.DownloadFile("https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip",zip);
                using(var sha=SHA256.Create())
                using(var input=File.OpenRead(zip))
                    if(BitConverter.ToString(sha.ComputeHash(input)).Replace("-","")!="4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3")
                        throw new InvalidDataException("Python SHA256 校验失败");
                break;
            }catch{if(i==3)throw; Thread.Sleep(1500*i);}
        }
        ZipFile.ExtractToDirectory(zip,stage);
        // The desktop worker supplies its own package directory through PYTHONPATH.
        File.Delete(Path.Combine(stage,"python312._pth"));
        Resource("wheels",Path.Combine(temp,"wheels.json"));
        Step("正在检测显卡并下载依赖…",10);
        Python(stage,temp,"online.py",14400);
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
            Resource("verify",Path.Combine(temp,"verify.py"));
            Resource("online",Path.Combine(temp,"online.py"));
            bool reuse=false;
            if(!repair && Directory.Exists(target)){
                Step("正在检查已有运行环境…",3);
                try{
                    Python(target,temp,"online.py --reuse",120);
                    Python(target,temp,"verify.py",240);
                    reuse=true;
                }catch(Exception e){File.WriteAllText(Path.Combine(temp,"reuse.log"),e.Message);}
            }
            if(!reuse){
                Bootstrap(stage,temp);
                Step("正在验证 ContentVec、FCPE 和推理依赖…",85);
                Python(stage,temp,"verify.py",240);
            }
            Step("正在安装 RVClive…",94);
            string core=Path.Combine(temp,"application.exe");
            Resource("application",core);
            if(!reuse){
                if(Directory.Exists(target)) Directory.Move(target,backup);
                Directory.Move(stage,target);
                moved=true;
            }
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
        repair=Array.Exists(args,s=>s.Equals("/repair",StringComparison.OrdinalIgnoreCase));
        bool first;
        using(var mutex=new Mutex(true,"Local\\RVCliveInstaller",out first)){
            if(!first)return 2;
            if(quiet)return Run();
            Application.EnableVisualStyles();
            if(MessageBox.Show("将为当前用户安装 RVClive "+Version+"。已有环境将优先复用。首次安装需联网下载 Python、推理库和基础模型（约 0.7 至 3.4 GB），请预留 16 GB 磁盘空间。继续安装？","RVClive 在线安装",MessageBoxButtons.OKCancel)!=DialogResult.OK)return 2;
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
