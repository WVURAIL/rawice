##################################################################################################
# raw_adc stuff
# iceboard adc Vpp = 0.5, and total 256 levels
# by pranav = yeet
##################################################################################################
import numpy as np
import h5py
import matplotlib.pylab as plt
import datetime
import glob
import os.path
from scipy.signal import get_window
import sys
import warnings
from scipy.optimize import curve_fit


class _LegacyAnalysisFactory:
    """Bind nested analysis helpers to an acquisition instance.

    Access through an instance (``acq.check_input(...)``) uses that instance.
    Access through the class (``raw_acq.check_input(...)``), which is used by
    older notebooks, uses the most recently loaded acquisition.
    """

    def __init__(self, analysis_class_name):
        self.analysis_class_name = analysis_class_name

    def __get__(self, instance, owner):
        def create_analysis(*args, **kwargs):
            acquisition = instance if instance is not None else owner._latest_instance
            if acquisition is None:
                raise RuntimeError(
                    "Load a raw_acq file before creating an analysis helper."
                )
            analysis_class = getattr(owner, self.analysis_class_name)
            return analysis_class(acquisition, *args, **kwargs)

        return create_analysis


def progressbar(it, prefix="", size=60, out=sys.stdout):
    '''
    
    Inputs: an array (length of array = number of acq files), a string (displayed at beginning of each line,
            a number (representing the width of the progress bar)
    Outputs: a progress bar denoted by a certain number of '#' corresponding to the percentage of files 
            that have been read
            
        This function is currently only called within the analyse_maser() class to give a visual representation
        of how many of the given files have been analysed.
        
    Example input: 
    array = [0, 1, 2]
    progressbar(array, "Computing Delay: ", 30)
    
    Example output:
    C: path\file0
    C: path\file1
    C: path\file2
    Loaded raw acq HDF5 file... .............................. 0/3
    Checking input ...
    Loaded raw acq HDF5 file... ##########.................... 1/3
    Checking input ...
    Loaded raw acq HDF5 file... ####################.......... 2/3
    Checking input ...
    Done computing delays: ################################### 3/3
    
    DONE reading files and getting delays
    
    Empty iterables complete without attempting to divide by zero.
        
    '''
    count = len(it)
    if count == 0:
        print(f"Done {prefix}\n", flush=True, file=out)
        return

    def show(j):
        x = int(size*j/count)
        print("{}[{}{}] {}/{}".format(prefix, u"#"*x, "."*(size-x), j, count), end='\r', file=out, flush=True)
    show(0)
    for i, item in enumerate(it):
        yield item
        show(i+1)
    print(f"Done {prefix}\n", flush=True, file=out)
    
def objective(x, amp, stability, phase, vertical):
    '''
    Fits the quantized sine wave with a fit and error from parameters
        x : list from 1 to 2048
        amp: amplitude of curve fit in units of voltage
        stability: error on the 10 MHz clock, unitless
        phase: phase shift in units of radians
        vertical: vertical shift of curve in units of voltage
        
        x/800MHz converts from integer steps from 1 to 2048 into units of time (1.25 ns)
    '''
    return np.abs(amp) * np.cos(2*np.pi*10*stability*x/800 + phase) + vertical
    
class raw_acq:
    '''
    
    Inputs: a string (path to a single acq file)
    Outputs: "Loaded raw acq file ... "
    
        Assigns the information in the HDF5 acq file to the object initialized with this class. A series of functions will 
        calculate values and assign them to this object.
    
    '''
    _latest_instance = None
    _legacy_state_fields = (
        "timestream",
        "timestamp",
        "crate",
        "slot",
        "adc_input",
        "start_time",
        "end_time",
    )

    def __init__(self, raw_acq_file, diagnostics = False):
        '''
        
        Inputs: a string (path to a single acq file), boolean initialized to false
        Outputs: n/a
        
        The path to the raw acq file is automatically passed to this function, which will called the read() function and 
        and the diagnostics() function if the boolean is set to true. The first argument, self, will tell all proceeding 
        functions to save information to the object defined by the class raw_acq.
        
        '''
        self.file = raw_acq_file
        self.read()
        if diagnostics: 
            self.diagostics()
        
    def read(self):
        '''
        
        Inputs: n/a
        Outputs: "Loaded raw acq HDF5 file ... "
        
        This function is what actually reads in the acq data and saves it to the object. The following values 
        are defined: timestream, timestamp, crate, slot, adc_input, start_time, end_time
        
        '''
        self.hdf5 = h5py.File(self.file,"r")
        index_map = self.hdf5['index_map']
        im_timestream = index_map['timestream'][:]
        #im_snapshot = index_map['snapshot'][:]
        adc_input_data = self.hdf5['adc_input'][:]
        crate_data = self.hdf5['crate'][:]
        slot_data = self.hdf5['slot'][:]
        timestamp_data = self.hdf5['timestamp'][:]
        timestream = self.hdf5['timestream'][:]
        if any(
            array.size == 0
            for array in (adc_input_data, crate_data, slot_data, timestamp_data, timestream)
        ):
            self.hdf5.close()
            raise ValueError(
                f"Acquisition file {os.fspath(self.file)!r} contains no frames."
            )
        adc_input = np.hstack(adc_input_data)
        crate = np.hstack(crate_data)
        slot = np.hstack(slot_data)
        timestamp = np.hstack(timestamp_data)
        adc_stream_len = timestream.shape[-1]

        fpga_counts = np.hstack(timestamp['fpga_count'])
        ctime = np.hstack(timestamp['ctime'])
        start_time = datetime.datetime.fromtimestamp(
            ctime[0], tz=datetime.timezone.utc
        ).isoformat()
        end_time = datetime.datetime.fromtimestamp(
            ctime[-1], tz=datetime.timezone.utc
        ).isoformat()

        adc_record_fpga_count_index = np.flatnonzero(
            np.r_[True, fpga_counts[1:] != fpga_counts[:-1]]
        )
        adc_record_ctime_index = np.flatnonzero(
            np.r_[True, ctime[1:] != ctime[:-1]]
        )
        adc_record_fpga_count = fpga_counts[adc_record_fpga_count_index]
        adc_record_ctime = ctime[adc_record_ctime_index]
        self.fpga_counts_between_raw_adc_capture = np.diff(adc_record_fpga_count)
        self.time_between_adc_capture = np.unique(self.fpga_counts_between_raw_adc_capture*2.56e-6)
        

        self.num_inputs = np.max(adc_input) + 1
        self.num_crates = np.max(crate) + 1
        self.num_slots = np.max(slot) + 1
        self.num_timestamps = adc_record_fpga_count.shape[0]
        self.timestream = timestream.astype(int)
        self.timestamp = timestamp
        self.crate = crate
        self.slot = slot
        self.adc_input = adc_input
        self.start_time = start_time
        self.end_time = end_time
        self.adc_record_ctime = adc_record_ctime
        self._publish_legacy_class_state()
        print("Loaded raw acq HDF5 file ... \r")

    def _publish_legacy_class_state(self):
        """Keep historical class-level access pointed at the newest file.

        New code should read data from the acquisition instance. The aliases
        remain for notebooks that call ``raw_acq(file)`` and then inspect
        ``raw_acq.timestream`` or call ``raw_acq.check_input(...)``.
        """
        acquisition_class = type(self)
        acquisition_class._latest_instance = self
        for field in self._legacy_state_fields:
            setattr(acquisition_class, field, getattr(self, field))

    def _input_mask(self, crate_number, slot_number, input_number):
        return (
            (self.crate == crate_number)
            & (self.slot == slot_number)
            & (self.adc_input == input_number)
        )
       
    def diagostics(self):
        '''
        
        Input: n/a
        Output: A list of information about the acq data acquisition as well as a graph that displays the time between
        adc captures. 
        
        You can call this by either calling the object.diagnostics(), or by setting the last argument of raw_acq() to true. 
        
        '''
        print("raw ACQ diagnostics ... \n")
        print(f"archive_version: {self.hdf5.attrs['archive_version'].decode()}")
        print(f"collection_server: {self.hdf5.attrs['collection_server'].decode()}")
        print(f"git_version_tag: {self.hdf5.attrs['git_version_tag'].decode()}")
        print(f"file_name: {self.hdf5.attrs['file_name']}")
        print(f"data_type: {self.hdf5.attrs['data_type'].decode()}")
        print(f"system_user: {self.hdf5.attrs['system_user'].decode()}")
        print(f"rawadc_version: {self.hdf5.attrs['rawadc_version']}")
        print(f"Timestamping_warning: {self.hdf5.attrs['timestamping_warning'].decode()}")
        print()

        print(f"ctime Timestamp of first raw_adc frame: {self.start_time}")
        print(f"ctime Timestamp of last raw_adc frame: {self.end_time}")
        print()
        
        plt.figure(figsize=(15,3))
        print(f"Time between raw_adc captures is either {self.time_between_adc_capture} seconds")
        number_adc_captures_to_plot = 150
        plt.scatter(np.arange(number_adc_captures_to_plot)+1,self.fpga_counts_between_raw_adc_capture[:number_adc_captures_to_plot]*2.56e-6)
        plt.ylabel("time since last capture (s)")
        plt.xlabel("rawadc capture number (first capture is #0)")
        plt.title("Time since last adc capture")
        
        
    class _CheckInput:
        '''
        
            Input: a single array corresponding to the input on the ICE board [crate number, slot number, input number]
                Note: input number should be between 0 and 15 (A1 and B8)
            Output: "Checking input [crate number, slot number, input number]..."
            
            This is a sub-class, so the raw_acq object must already exist in order to define this one. It will define a new object
            that holds information for a single input. 
            
        '''
        def __init__(single_inp, acquisition, input_to_check):
            '''
            
            Input: a single array corresponding to the input on the ICE board [crate number, slot number, input number]
            Output: n/a
            
            Initializes the object and calls a series of functions to calculate and save values. This runs automatically when you run 
            check_input()
            
            '''
            print(f"Checking input {input_to_check} ... \r")
            single_inp.acquisition = acquisition
            single_inp.input_to_check = input_to_check
            single_inp.get_timestream_for_input()
            single_inp.get_single_input_rms()
            single_inp.get_fft_of_adc_counts()
            single_inp.get_fgpa_count_for_input()
        
        def get_timestream_for_input(single_inp):
            '''
            
            Input: an array (passed from init())
            Outputs: n/a
            
            Defines the value 'input id' which holds the information for the crate and slot number of the ICE Board as well as the
            input number. Also save the values of time_stamps, which hold the times for each snapshot. Lastly, defines the time streams 
            which are quantized sine waves for the input. 
            
            This function is automatically called when the check_input() object gets initialized.
            
            '''
            itc = single_inp.input_to_check
            if len(itc) != 3:
                raise ValueError("input_to_check must be [crate, slot, input].")

            crate_number = itc[0]
            slot_number = itc[1]
            input_number = itc[2]

            acquisition = single_inp.acquisition
            input_mask = acquisition._input_mask(
                crate_number,
                slot_number,
                input_number,
            )
            if not np.any(input_mask):
                raise ValueError(
                    "No acquisition data found for "
                    f"[crate={crate_number}, slot={slot_number}, input={input_number}]."
                )

            single_inp.time_stamps = acquisition.timestamp[input_mask]
            single_inp.time_streams = acquisition.timestream[input_mask]
            input_id = {}
            input_id["crate"] = crate_number 
            input_id["slot"] = slot_number
            input_id["input"] = input_number
            single_inp.input_id = input_id
    
        def get_rms_std(single_inp):
            '''
            
            Input: an array (passed from init())
            Outputs: n/a
            
            This function defines the following values: standard deviation of the acd data and the root-mean-square
            of the acd data. 
            
            This function is automatically called when the check_input() object gets initialized.
            
            '''
            istream = single_inp.time_streams
            adc_std = np.std(istream, axis=1)
            adc_rms =  np.sqrt(np.mean(np.square(istream), axis = 1))
            single_inp.adc_std = adc_std
            single_inp.adc_rms = adc_rms

        def get_fft_of_adc_counts(single_inp):
            '''
            
            Input: an array (passed from init())
            Outputs: n/a
            
            This function defines the following values: the fast Fourier Transform of the time stream data (quantized sine waves) which 
            which converts the data from position space to frequency space, the magnitude of the fast Fourier Transform, and the angles 
            associated with the fast Fourier Transform in units of radians.
            
            This function is automatically called when the check_input() object gets initialized.
            
            '''
            istream = single_inp.time_streams
            window = get_window('blackmanharris',2048)
            ffted_data = np.fft.fft(istream*window, axis=1)
            single_inp.fft = ffted_data[:,:ffted_data.shape[1] // 2]
            single_inp.mag_fft = np.abs(ffted_data)[:,:ffted_data.shape[1] // 2]
            single_inp.angle_fft = np.angle((ffted_data)[:,:1024])
            
        
        def get_single_input_rms(single_inp):
            '''
            
            Input: an array (passed from init())
            Outputs: n/a
            
            This function is automatically called when the check_input() object gets initialized.            
            
            '''
            istream = single_inp.time_streams
            single_inp.rms = np.sqrt(np.mean(np.square(istream), axis = 1))

        def get_fgpa_count_for_input(single_inp):
            '''
            
            Input: an array (passed from init())
            Outputs: n/a
            
            This function isolates the time at each fpga snapshot and saves it to its own list.
            
            This function is automatically called when the check_input() object gets initialized.           
            
            '''
            single_inp.time_fpga_count = single_inp.time_stamps["fpga_count"]
            
        def inspect_maser(single_inp):
            '''
            
            Input: an array (representing the input to check)
            Outputs: n/a
            
            This function first determines the index corresponding to 10 MHz, which is related to the 10 MHz clocks.
            Then, it defines the angles for each of those 10 MHz indeces accross all snapshots and calculates the 
            tau values for those angles. 
            
            '''
            tenMHz_index = int(np.round(10/(400/1024)))
            angles = single_inp.angle_fft[:,tenMHz_index]
            single_inp.angles = angles
            angles = np.unwrap(angles - angles[0])
            single_inp.tau = angles/2/np.pi/10e6 # angle/nu; tau in seconds
            
            
            
        def plot_single_input_diagnostics(single_inp):
            '''
            
            
            
            '''
            single_inp.get_rms_std()
            single_inp.get_fft_of_adc_counts()
            #########################################################################################################
            fig, axd = plt.subplot_mosaic([['rms'],
                                       ['fft']],
                                      figsize=(15, 10), constrained_layout=True)
            #########################################################################################################
            fig.suptitle(
                f"crate number.slot number.input_number = {single_inp.input_to_check[0]}.{single_inp.input_to_check[1]}.{single_inp.input_to_check[2]}")
            axd["rms"].set_title('root mean square of adc counts')
            axd["rms"].axhline([128], c = 'r')
            axd["rms"].axhline([0], c = 'r')
            axd["rms"].set_ylabel('rms')
            axd["rms"].set_xlabel('fpga count number')
            axd["rms"].scatter(single_inp.time_stamps['fpga_count'],single_inp.adc_rms)
            axd["fft"].set_xlabel('frequency (MHz)')
            axd["fft"].set_ylabel('fpga_count')
            axd["fft"].imshow(
                single_inp.mag_fft, 
                aspect='auto', 
                vmin = np.percentile(single_inp.mag_fft,5), 
                vmax = np.percentile(single_inp.mag_fft,95), 
                extent=[800, 400, single_inp.time_stamps['fpga_count'][-1], single_inp.time_stamps['fpga_count'][0]]
            )
            fig.show()
        
        def get_curve_fit(single_input):
            amp = []
            amp_error = []
            freq_stability = []
            freq_err = []
            phase = [] 
            tau_err = []
            vertical = []
            vertical_error = []
            phase_err = []
            
            #change the names so they make sense phase_err -> tau_err
            
            num_frames = single_input.time_streams.shape[0]
            for i in range(num_frames):
                #get each timestream for fitting
                ylist = single_input.time_streams[i]
                xlist = np.arange(1, len(ylist) + 1)
                yerror = np.ones(len(xlist)) * 1/np.sqrt(12)

                #fit the sine wave
                #print(i)
                popt, cov = curve_fit(objective, xlist, ylist, sigma=yerror, p0=[2, 1.0, 1.25*np.pi, 1], 
                                      bounds=([-127, 0, 0, -128],[127, 2, 4*np.pi, 127]))
                err = np.sqrt(np.diag(cov))
                
                #check the error
                #if the phase error is huge , rerun the curvefit again with different p0 value for phase
                if err[2] > 100:
                    popt, cov = curve_fit(objective, xlist, ylist, sigma=yerror, p0=[2, 1.0, .5*np.pi, 1], 
                                      bounds=([-127, 0, 0, -128],[127, 2, 4*np.pi, 127]))
                    err = np.sqrt(np.diag(cov))
                
                #save values to list for each of the 2048 snapshots
                amp.append(np.abs(popt[0]))
                amp_error.append(err[0])
                
                freq_stability.append(popt[1])
                freq_err.append(err[1])
                
                phase.append(popt[2])   #in seconds
                phase_err.append(err[2])
                
                #calculated by propogation of error
                tau_err.append((popt[2]/(2*np.pi*(10*popt[1]/800)))*(np.sqrt((err[2]/popt[2])**2 + (err[1]/popt[1])**2))) 
                
                vertical.append(popt[3])
                vertical_error.append(err[3])
                #popt[2]/2/np.pi/(popt[1]*10e6)/(10e-9)
                

                
                
            
            single_input.amp = amp
            single_input.amp_err = amp_error
            single_input.phase = phase
            single_input.tau_err = tau_err
            single_input.freq_stability = freq_stability
            single_input.freq_err = freq_err
            single_input.vert = vertical
            single_input.vert_err = vertical_error
            single_input.phase_err = phase_err   #change!
            
            phase_array = np.asarray(phase)
            single_input.phase_unwrapped = np.unwrap(phase_array - phase_array[0])
            # Preserve the historical calculation, which uses the stability
            # from the final fit for every phase sample. Its scientific
            # interpretation needs validation before changing that behavior.
            single_input.tau_shift = [(val/2/np.pi/(popt[1]*10e6)/1e-9) for val in single_input.phase_unwrapped]
            for val in range(num_frames):
                if single_input.phase_err[val] > 1e7:
                    print(val)
            #why 10e6 and 1.25e-9


        def get_single_curve_fit(single_input, i):
            #make a function that just does the curve fit and saves it to the object single_input

            #get the timestream plot ready
            ylist = single_input.time_streams[i]
            xlist = np.arange(1, len(ylist) + 1)
            yerror = np.ones(len(xlist)) * 1/np.sqrt(12)
            
            #print(single_input.phase_err[i])
            

            xline = np.arange(min(xlist), max(xlist), 1)
            yline = objective(xline, single_input.amp[i], single_input.freq_stability[i], single_input.phase[i], single_input.vert[i])
            
            #plot timestream with curve fit overlayed
            fig, ax = plt.subplots(figsize=(20, 10))
            plt.plot(xlist, ylist)
            plt.plot(xline, yline)
            plt.title('Single input curve fit')
            #plt.legend()
            
            #save b parameter and d
            #get avg of d, then do curve fit again with a set d value
            #save error to plot the b val with error bars  
            
            fit_indices = np.arange(len(single_input.tau_shift))
            fig, ax = plt.subplots(figsize=(20,10))
            #ax.plot(xlist, tau_shift, '.')
            ax.errorbar(fit_indices, single_input.tau_shift, yerr=single_input.tau_err, fmt=',', ecolor='orange')
            ax.set_title('Tau shift')
            ax.set_ylabel(r'$\Delta$ $\tau$ (ns)')
            
            fig, ax1 = plt.subplots(figsize=(20,10))
            #ax1.errorbar(xlist, single_input.freq_stability, yerr=single_input.freq_err, fmt='.', ecolor='orange')
            ax1.plot(fit_indices, single_input.freq_stability, '.')
            ax1.set_title('Frequency Stability')
            
            fig, ax2 = plt.subplots(figsize=(20,10))
            #ax2.errorbar(xlist, single_input.amp, yerr=single_input.amp_err, fmt='.', ecolor='orange')
            ax2.plot(fit_indices, single_input.amp, '.')
            ax2.set_title('Amplitude')
            
                
            
    
    class _CheckIceboard:
        """
            Check adc rms of all inputs of an iceboard of a given crate and slot from a singel raw_acq file
        """
        def __init__(iceboard, acquisition, crate, slot): #, time_slice):
            '''
            
            
            
            '''
            #iceboard.time_slice = time_slice
            iceboard.acquisition = acquisition
            iceboard.crate = crate
            iceboard.slot = slot
            iceboard.full_acq_capture_diagnostic()
        
        def full_acq_capture_diagnostic(iceboard): 
            """
                reads all data from a single raw_acq file and computes rms and std and plots histgram of all the adc inputs
            """
            #if iceboard.time_slice: 
            #    timeslice = iceboard.time_slice
            ant_std = np.zeros(16)
            ant_rms = np.zeros(16)
            plt.figure(figsize=(15,8))
            acquisition = iceboard.acquisition
            plt.suptitle(f"total adc_rms of (crate,slot){iceboard.crate}{iceboard.slot} between {acquisition.start_time} and {acquisition.end_time}")
            #print("\n\n")
            #print("(crate,slot,input),rms,log2std")
            for i in range(16):
                input_mask = acquisition._input_mask(
                    iceboard.crate,
                    iceboard.slot,
                    i,
                )
                ant0_data = acquisition.timestream[input_mask]
                #ant_rms[i] = np.sqrt(np.mean(ant0_data)**2)
                #ant_std[i] =  np.log2(np.std(ant0_data))
                #print(f"({check_crate},{check_slot},{i}),{ant_rms[i]:1.3f},{ant_std[i]:1.3f}")
                plt.subplot(4,4,i+1)
                hist, bin_edges = np.histogram(ant0_data, bins=256,  density=True)
                plt.plot(bin_edges[1:], hist)
                plt.title(f'input: {i}')
                plt.tight_layout()
            plt.show()

    check_input = _LegacyAnalysisFactory("_CheckInput")
    check_iceboard = _LegacyAnalysisFactory("_CheckIceboard")

            
class analyse_maser: 
    '''
    
    
    
    '''
    def __init__(self, raw_acq_folder, maser_input, num_files = None):
        '''
        
        
        
        '''
        self.folder_path = raw_acq_folder
        self.maser_input = maser_input
        self.num_files = num_files
        self.read()
        print("DONE reading files and getting delays")
        #self.plot_delays()
        #self.get_allan_deviation()
    
    def read(self):
        '''
        
        
        
        '''
        files = _list_acquisition_files(self.folder_path)
        if self.num_files is not None:
            files = files[:self.num_files]
        if not files:
            raise FileNotFoundError(
                f"No acquisition files found in {os.path.abspath(self.folder_path)!r}."
            )

        print(*files, sep = "\n")
        taus = []
        delays = []
        angles = []
        num_files = len(files)
        input_to_check = self.maser_input
        for i in progressbar(range(num_files), "Computing Delay: ", 80):
            file_name = files[i]
            try:
                acquisition = raw_acq(file_name)
            except (OSError, KeyError, ValueError) as error:
                warnings.warn(f"Skipping unreadable acquisition file {file_name!r}: {error}")
                continue
            maser = acquisition.check_input(input_to_check)
            maser.inspect_maser()
            taus.append(maser.time_fpga_count)
            delays.append(maser.tau)
            angles.append(maser.angles)

        if not taus:
            raise OSError(
                f"No readable acquisition files were found in {os.path.abspath(self.folder_path)!r}."
            )
            
        self.fpgatime = np.concatenate(taus, axis = 0)
        self.angles = np.concatenate(angles, axis = 0)
        self.delays = np.concatenate(delays, axis = 0)
        self.angles = np.unwrap(self.angles)
        self.taus = self.angles/2/np.pi/10e6/1e-9
       
      
    
    def plot_delays(self):
        '''
        
        
        
        '''
        weeks = self.fpgatime*2.56e-6/60/60/24/7
        timesaxis = weeks
        time_axis = "Weeks"
        if weeks.max() < 5:
            days = self.fpgatime*2.56e-6/60/60/24
            timesaxis = days
            time_axis = "Days"
            if days.max() < 5:
                hours = self.fpgatime*2.56e-6/60/60
                timesaxis = hours
                time_axis = "Hours"
                if hours.max() < 2: 
                    seconds = self.fpgatime*2.56e-6
                    timesaxis = seconds
                    time_axis = "seconds"
        plt.figure(figsize=(13,4))
        plt.scatter(timesaxis,(self.taus), s= 0.1, c = 'k', marker = '.')  #come back to for 1e-9
        plt.xlabel(time_axis)
        plt.ylabel(r" $\Delta(\tau)$ (ns)")
        #plt.savefig("figure/gpsvmaser.pdf",dpi = 300, format = "pdf", bbox_inches='tight')
        self.plt = plt
        
    def get_allan_deviation(self):
        '''
        
        Inputs: n/a
        Outputs: a plot of the overlapping Allan deviation against averaging time (black), and an expected level (green)
        
        This function works out how stable the clock is from its delays. The values are saved as adevs and adev_taus.
        It treats the snapshots as evenly spaced, and warns if there are gaps between them.
        
        '''
        import allantools as allan 
        taus_from_fpga_counts = self.fpgatime*2.56e-6 #time of every fpga caputure in seconds
        steps = np.diff(taus_from_fpga_counts)
        step = np.median(steps) #seconds from one snapshot to the next
        gaps = np.count_nonzero(np.abs(steps - step) > step/2)
        if gaps:
            warnings.warn(f"{gaps} of {len(steps)} snapshots are not {step:.4g} s after the one before, so the Allan deviation is approximate.")
        #taus is in ns, and the Allan deviation needs seconds
        (taus, adevs, errors, ns) = allan.oadev(self.taus*1e-9, rate = 1/step, data_type = "phase", taus = taus_from_fpga_counts)
        self.adevs = adevs
        self.adev_taus = taus
        adev_exp = [(1/x)*(2*1e-10)*((3/2)**(1/2)) for x in taus]
        plt.figure(figsize=(6.5,5))
        plt.loglog(taus,adevs, c = 'k', lw = 1)
        plt.loglog(taus, adev_exp, marker = ',', c = 'green')
        plt.loglog()
        plt.ylabel("Allan Deviation")
        plt.xlabel("Time (s)")
        plt.grid()
        #plt.savefig("figure/adev.pdf",dpi = 300, format = "pdf", bbox_inches='tight')
        self.plt = plt
    
        
def _list_acquisition_files(folder_path):
    """Return regular, unlocked acquisition files in deterministic order.

    Historical notebooks pass both directory names and wildcard patterns.
    """
    folder_path = os.fspath(folder_path)
    if glob.has_magic(folder_path):
        pattern = folder_path
    elif os.path.isdir(folder_path):
        pattern = os.path.join(folder_path, "*")
    else:
        pattern = folder_path
    files = glob.glob(pattern)
    return sorted(
        file_path
        for file_path in files
        if os.path.isfile(file_path) and not file_path.lower().endswith(".lock")
    )


def get_newest_file(folder_path):
    '''
    
    
    
    '''
    files = _list_acquisition_files(folder_path)
    if not files:
        raise FileNotFoundError(
            f"No acquisition files found in {os.path.abspath(folder_path)!r}."
        )
    newest_file = max(files, key=os.path.getmtime)
    return newest_file

def get_second_newest_file(folder_path):
    '''
    
    
    
    '''
    files = _list_acquisition_files(folder_path)
    if len(files) < 2:
        raise FileNotFoundError(
            f"Fewer than two acquisition files found in {os.path.abspath(folder_path)!r}."
        )
    newest_file = max(files, key=os.path.getmtime)
    files.remove(newest_file)
    newest_file = max(files, key=os.path.getmtime)
    return newest_file
