#include <QApplication>
#include <QTimer>

#include "MainWindow.h"

int main(int argc, char *argv[])
{
    // 创建 Qt 应用程序对象，负责整个 GUI 生命周期管理。
    QApplication app(argc, argv);

    // 创建并显示主窗口。
    MainWindow window;
    window.show();

    // 为自动化验证预留可选退出逻辑，正常手工运行时不会触发。
    bool ok = false;
    const int autoQuitMs = qEnvironmentVariableIntValue("DEMO_AUTO_QUIT_MS", &ok);
    if (ok && autoQuitMs > 0) {
        QTimer::singleShot(autoQuitMs, &app, &QApplication::quit);
    }

    // 进入 Qt 事件循环。
    return app.exec();
}
