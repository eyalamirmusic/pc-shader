// pc-shader on EACP + MakeASound. See PcApp.h, and Headless.h for --headless.

#include "Headless.h"
#include "PcApp.h"

#include <eacp/Core/App/App.h>

int main(int argc, char** argv)
{
    eacp::Apps::setCommandLineArgs(argc, argv);

    if (PcShader::wantsHeadless())
        return eacp::Apps::runConsole(PcShader::runHeadless);

    return eacp::Apps::run<PcShader::PcApp>();
}
