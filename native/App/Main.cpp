// pc-shader on EACP + MakeASound. See PcApp.h.

#include "PcApp.h"

#include <eacp/Core/App/App.h>

int main(int argc, char** argv)
{
    return eacp::Apps::run<PcShader::PcApp>(argc, argv);
}
