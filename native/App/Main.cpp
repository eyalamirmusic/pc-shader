// pc-shader on EACP + MakeASound. See PcApp.h, Headless.h for --headless and
// Replay.h for --headless --replay.

#include "Headless.h"
#include "PcApp.h"

#if PCSHADER_HAS_KERNELS
#include "Replay.h"
#endif

#include <eacp/Core/App/App.h>

int main(int argc, char** argv)
{
    eacp::Apps::setCommandLineArgs(argc, argv);

#if PCSHADER_HAS_KERNELS
    if (PcShader::wantsHeadless() && PcShader::wantsReplay())
        return eacp::Apps::runConsole(PcShader::runReplay);
#endif

    if (PcShader::wantsHeadless())
        return eacp::Apps::runConsole(PcShader::runHeadless);

    return eacp::Apps::run<PcShader::PcApp>();
}
